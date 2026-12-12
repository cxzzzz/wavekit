from __future__ import annotations

from pathlib import Path
from unittest.mock import patch

import numpy as np

from wavekit import VcdReader


def _write_vcd(path: Path, body: str) -> str:
    path.write_text(body, encoding='utf-8')
    return str(path)


def test_clock_cache_reuses_clock_across_loads_reset_edges_and_windows(tmp_path: Path) -> None:
    vcd = _write_vcd(
        tmp_path / 'basic.vcd',
        '\n'.join(
            [
                '$timescale 1ns $end',
                '$scope module tb $end',
                '$var wire 1 ! clk $end',
                '$var wire 1 " rst_n $end',
                '$var wire 8 # a [7:0] $end',
                '$var wire 80 $ wide [79:0] $end',
                '$upscope $end',
                '$enddefinitions $end',
                '#0',
                '0!',
                '0"',
                'b00000001 #',
                f'b{"1" * 80} $',
                '#5',
                '1!',
                '#10',
                '0!',
                '1"',
                'b00000010 #',
                '#15',
                '1!',
                '#20',
                '0!',
                'b00000011 #',
                '#25',
                '1!',
                '#30',
                '0!',
                'b00000100 #',
                '#35',
                '1!',
                '#40',
                '0!',
            ]
        )
        + '\n',
    )

    with VcdReader(vcd) as reader:
        clk_loads = 0
        orig_load = reader._load_value_changes

        def counting_load(signal, value_mapping, start_time=None, end_time=None):
            nonlocal clk_loads
            if signal.full_name == 'tb.clk':
                clk_loads += 1
            return orig_load(signal, value_mapping, start_time=start_time, end_time=end_time)

        with patch.object(reader, '_load_value_changes', side_effect=counting_load):
            w_neg = reader.load_waveform('tb.a', clock='tb.clk')
            w_pos = reader.load_waveform('tb.a', clock='tb.clk', sample_on_posedge=True)
            w_rst = reader.load_waveform(
                'tb.a', clock='tb.clk', reset='tb.rst_n', reset_active_level='low'
            )
            w_win_time = reader.load_waveform('tb.a', clock='tb.clk', start_time=10, end_time=35)
            w_win_cycle = reader.load_waveform('tb.a', clock='tb.clk', start_cycle=1, end_cycle=4)
            w_mask = reader.load_unknown_mask('tb.a', clock='tb.clk')
            w_wide = reader.load_waveform('tb.wide', clock='tb.clk')

        # Once for negedge (reused by reset/window/mask/wide), once for posedge
        assert clk_loads == 2
        assert w_neg.value.tolist() == [1, 2, 3, 4, 4]
        assert w_pos.value.tolist() == [1, 2, 3, 4]
        assert w_rst.value.tolist() == [2, 3, 4, 4]
        assert w_rst.cycle.tolist() == [1, 2, 3, 4]
        assert w_win_time.value.tolist() == [2, 3, 4]
        assert w_win_time.cycle.tolist() == [1, 2, 3]
        assert w_win_cycle.value.tolist() == [2, 3, 4]
        assert w_win_cycle.cycle.tolist() == [1, 2, 3]
        assert w_mask.value.tolist() == [0, 0, 0, 0, 0]
        assert w_wide.value.tolist() == [(1 << 80) - 1] * 5

        assert len(reader._clock_cache) == 2

    assert len(reader._clock_cache) == 0


def test_clock_cache_shares_entry_for_aliased_clocks(tmp_path: Path) -> None:
    vcd = _write_vcd(
        tmp_path / 'alias_clk.vcd',
        '\n'.join(
            [
                '$timescale 1ns $end',
                '$scope module tb $end',
                '$var wire 1 ! clk $end',
                '$var wire 4 " a [3:0] $end',
                '$scope module dut $end',
                '$var wire 1 ! clk $end',
                '$var wire 4 # b [3:0] $end',
                '$upscope $end',
                '$upscope $end',
                '$enddefinitions $end',
                '#0',
                '0!',
                'b0001 "',
                'b0010 #',
                '#5',
                '1!',
                '#10',
                '0!',
                'b0011 "',
                'b0100 #',
            ]
        )
        + '\n',
    )

    with VcdReader(vcd) as reader:
        clk_loads = 0
        orig_load = reader._load_value_changes

        def counting_load(signal, value_mapping, start_time=None, end_time=None):
            nonlocal clk_loads
            if signal.base_name == 'clk':
                clk_loads += 1
            return orig_load(signal, value_mapping, start_time=start_time, end_time=end_time)

        with patch.object(reader, '_load_value_changes', side_effect=counting_load):
            wa = reader.load_waveform('tb.a', clock='tb.clk')
            wb = reader.load_waveform('tb.dut.b', clock='tb.dut.clk')

        assert clk_loads == 1
        assert len(reader._clock_cache) == 1
        assert wa.value.tolist() == [1, 3]
        assert wb.value.tolist() == [2, 4]


def test_clock_cache_separates_bit_sliced_clocks(tmp_path: Path) -> None:
    vcd = _write_vcd(
        tmp_path / 'bus_clk.vcd',
        '\n'.join(
            [
                '$timescale 1ns $end',
                '$scope module tb $end',
                '$var wire 2 ! clk_bus [1:0] $end',
                '$var wire 4 " data [3:0] $end',
                '$upscope $end',
                '$enddefinitions $end',
                '#0',
                'b00 !',
                'b0001 "',
                '#5',
                'b01 !',
                '#10',
                'b00 !',
                'b0010 "',
                '#15',
                'b10 !',
                '#20',
                'b00 !',
                'b0011 "',
                '#25',
                'b01 !',
                '#30',
                'b00 !',
            ]
        )
        + '\n',
    )

    with VcdReader(vcd) as reader:
        w0 = reader.load_waveform('tb.data', clock='tb.clk_bus[0]', sample_on_posedge=True)
        w1 = reader.load_waveform('tb.data', clock='tb.clk_bus[1]', sample_on_posedge=True)

        assert len(reader._clock_cache) == 2
        assert w0.time.tolist() == [5, 25]
        assert w1.time.tolist() == [15]


def test_clock_cache_lru_eviction_and_close_clears(tmp_path: Path) -> None:
    n_clocks = 17
    lines = ['$timescale 1ns $end', '$scope module tb $end']
    for i in range(n_clocks):
        lines.append(f'$var wire 1 {chr(33 + i)} clk_{i} $end')
    lines.append(f'$var wire 4 {chr(33 + n_clocks)} data [3:0] $end')
    lines.extend(['$upscope $end', '$enddefinitions $end', '#0'])
    for i in range(n_clocks):
        lines.append(f'0{chr(33 + i)}')
    lines.append(f'b0001 {chr(33 + n_clocks)}')
    lines.append('#5')
    for i in range(n_clocks):
        lines.append(f'1{chr(33 + i)}')
    lines.append('#10')
    for i in range(n_clocks):
        lines.append(f'0{chr(33 + i)}')
    vcd = _write_vcd(tmp_path / 'many_clks.vcd', '\n'.join(lines) + '\n')

    reader = VcdReader(vcd)
    for i in range(16):
        reader.load_waveform('tb.data', clock=f'tb.clk_{i}')
    assert len(reader._clock_cache) == 16

    # Touch clk_0 so clk_1 becomes the least recently used entry.
    clk_0_key = (reader._clock_cache_key(reader.get_signal('tb.clk_0')), False)
    clk_1_key = (reader._clock_cache_key(reader.get_signal('tb.clk_1')), False)
    clk_16_key = (reader._clock_cache_key(reader.get_signal('tb.clk_16')), False)
    reader.load_waveform('tb.data', clock='tb.clk_0')
    reader.load_waveform('tb.data', clock='tb.clk_16')

    assert len(reader._clock_cache) == 16
    assert clk_0_key in reader._clock_cache
    assert clk_1_key not in reader._clock_cache
    assert clk_16_key in reader._clock_cache

    reader.close()
    assert len(reader._clock_cache) == 0


def test_wellen_decode_fast_path_and_xz_paths(tmp_path: Path) -> None:
    wide_val = (0xABCD << 64) | 0x1234_5678_9ABC_DEF0
    wide_bin = f'{wide_val:080b}'
    wide_xz = '0' * 72 + '1x0z1010'
    vcd = _write_vcd(
        tmp_path / 'decode.vcd',
        '\n'.join(
            [
                '$timescale 1ns $end',
                '$scope module tb $end',
                '$var wire 1 ! clk $end',
                '$var wire 8 " desc [7:0] $end',
                '$var wire 8 # asc [0:7] $end',
                '$var wire 80 $ wide [79:0] $end',
                '$upscope $end',
                '$enddefinitions $end',
                '#0',
                '0!',
                'b10110100 "',
                'b10110100 #',
                f'b{wide_bin} $',
                '#5',
                '1!',
                '#10',
                '0!',
                'b10x1z100 "',
                'b10x1z100 #',
                f'b{wide_xz} $',
                '#15',
                '1!',
            ]
        )
        + '\n',
    )

    with VcdReader(vcd) as reader:
        # Full-width and bit-slice load_waveform with xz_value=0 and xz_value=1
        assert reader.load_waveform('tb.desc', clock='tb.clk', xz_value=0).value.tolist() == [
            0b10110100,
            0b10010100,
        ]
        assert reader.load_waveform('tb.desc', clock='tb.clk', xz_value=1).value.tolist() == [
            0b10110100,
            0b10111100,
        ]
        assert reader.load_waveform('tb.desc[5:2]', clock='tb.clk', xz_value=0).value.tolist() == [
            0b1101,
            0b0101,
        ]
        assert reader.load_waveform('tb.desc[5:2]', clock='tb.clk', xz_value=1).value.tolist() == [
            0b1101,
            0b1111,
        ]
        # Ascending bit range [0:7] slice [2:5] selects the same raw bit positions 2..5
        assert reader.load_waveform('tb.asc[2:5]', clock='tb.clk', xz_value=0).value.tolist() == [
            0b1101,
            0b0101,
        ]
        # >64-bit signal full-width and slice
        assert reader.load_waveform('tb.wide', clock='tb.clk', xz_value=0).value.tolist() == [
            wide_val,
            0b10001010,
        ]
        assert reader.load_waveform('tb.wide[7:0]', clock='tb.clk', xz_value=1).value.tolist() == [
            0xF0,
            0b11011010,
        ]
        # load_unknown_mask on 2-state and 4-state samples
        assert reader.load_unknown_mask('tb.desc', clock='tb.clk').value.tolist() == [
            0,
            0b00101000,
        ]
        assert reader.load_unknown_mask(
            'tb.desc', clock='tb.clk', include_x=True, include_z=False
        ).value.tolist() == [0, 0b00100000]
        assert reader.load_unknown_mask('tb.desc[5:2]', clock='tb.clk').value.tolist() == [
            0,
            0b1010,
        ]
        # Custom non-standard mapping (invert 0 and 1)
        desc_sig = reader.get_signal('tb.desc')
        inverted = reader._load_value_changes(desc_sig, {'0': 1, '1': 0, 'x': 0, 'z': 0})
        assert np.array_equal(inverted[:, 1], np.array([0b01001011, 0b01000011], dtype=np.uint64))
