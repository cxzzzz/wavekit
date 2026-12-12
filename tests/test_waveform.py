import numpy as np
import pytest

from wavekit import Waveform


def build_waveform(values, width, signed=False):
    value = np.array(values)
    cycle = np.arange(len(value))
    time = cycle * 10
    return Waveform(value, cycle=cycle, time=time, width=width, signed=signed)


# ==========================================
# Metadata and Basics
# ==========================================


def test_metadata_and_copy():
    wave = build_waveform([1, 2, 3], width=8, signed=False)
    assert wave.width == 8
    assert wave.signed is False
    assert wave.signal is None

    record = wave.data
    assert len(record) == 3
    assert record.dtype.names == ('time', 'cycle', 'value')
    assert np.all(record['time'] == wave.time)
    assert np.all(record['cycle'] == wave.cycle)
    assert np.all(record['value'] == wave.value)

    # Deprecated read-only alias: .clock returns the .cycle array.
    assert wave.clock is wave.cycle
    with pytest.raises(AttributeError):
        wave.clock = np.arange(3)

    copied = wave.copy()
    copied.value[0] = 99
    assert wave.value[0] == 1


# ==========================================
# Arithmetic Operations
# ==========================================


def test_arithmetic_waveform():
    wave = build_waveform([1, 2, 3, 4], width=8)
    other = build_waveform([1, 2, 3, 4], width=8)

    assert np.all((wave + other).value == np.array([2, 4, 6, 8]))
    assert (wave + other).width == 9
    assert np.all((wave - other).value == np.array([0, 0, 0, 0]))
    assert (wave - other).width == 8
    assert np.all((wave * other).value == np.array([1, 4, 9, 16]))
    assert (wave * other).width == 16
    assert np.allclose((wave / other).value, np.array([1, 1, 1, 1]))
    assert (wave / other).width is None
    assert np.all((wave // other).value == np.array([1, 1, 1, 1]))
    assert (wave // other).width == 8


def test_arithmetic_scalar():
    wave = build_waveform([1, 2, 3, 4], width=8)

    assert np.all((wave + 1).value == np.array([2, 3, 4, 5]))
    assert (wave + 1).width == 9
    assert np.all((wave - 1).value == np.array([0, 1, 2, 3]))
    assert (wave - 1).width == 8
    assert np.all((wave * 3).value == np.array([3, 6, 9, 12]))
    assert (wave * 3).width == 10
    assert np.allclose((wave / 5).value, np.array([0.2, 0.4, 0.6, 0.8]))
    assert (wave / 5).width is None
    assert np.all((wave // 5).value == np.array([0, 0, 0, 0]))
    assert (wave // 5).width == 8

    assert np.all((1 + wave).value == np.array([2, 3, 4, 5]))
    assert (1 + wave).width == 9
    assert np.all((10 - wave).value == np.array([9, 8, 7, 6]))
    assert (10 - wave).width == 8
    assert np.all((3 * wave).value == np.array([3, 6, 9, 12]))
    assert (3 * wave).width == 10
    assert np.allclose((20 / wave).value, np.array([20, 10, 6.6666667, 5]))
    assert (20 / wave).width is None
    assert np.all((5 // wave).value == np.array([5, 2, 1, 1]))
    assert (5 // wave).width == int.bit_length(5)


def test_arithmetic_width():
    wave = build_waveform([1, 2, 3], width=64)
    other = build_waveform([1, 2, 3], width=64)

    assert (wave + other).width == 64
    assert (wave - other).width == 64
    assert (wave * other).width == 64

    # Error cases
    wave_large = build_waveform([1, 2, 3], width=65)
    other_large = build_waveform([1, 2, 3], width=65)
    with pytest.raises(ValueError):
        _ = wave_large + other_large


def test_arithmetic_signedness_error():
    signed_wave = build_waveform([1, 2, 3], width=8, signed=True)
    unsigned_wave = build_waveform([1, 2, 3], width=8, signed=False)
    with pytest.raises(ValueError):
        _ = signed_wave + unsigned_wave


def test_mod_pow_ne():
    wave = build_waveform([2, 3, 4], width=8)
    other = build_waveform([1, 2, 3], width=8)

    assert np.all((wave % other).value == np.array([0, 1, 1]))
    assert (wave % other).width == 8
    assert np.all((5 % wave).value == np.array([1, 2, 1]))
    assert (5 % wave).width == int.bit_length(5)

    assert np.all((wave**other).value == np.array([2, 9, 64]))
    assert (wave**other).width == 64
    assert np.all((wave != other).value == np.array([1, 1, 1]))
    assert (wave != other).width == 1


# ==========================================
# Logical Operations
# ==========================================


def test_logical_ops():
    value = np.array([1, 2, 3, 4], dtype=np.uint64)
    other_value = np.array([4, 3, 2, 1], dtype=np.uint64)
    wave = build_waveform(value, width=12)
    other = build_waveform(other_value, width=12)

    assert np.all((wave & other).value == (value & other_value))
    assert (wave & other).width == 12
    assert np.all((wave | other).value == (value | other_value))
    assert (wave | other).width == 12
    assert np.all((wave ^ other).value == (value ^ other_value))
    assert (wave ^ other).width == 12
    assert np.all((~wave).value == ((~value) & ((1 << 12) - 1)))
    assert (~wave).width == 12
    assert np.all((wave == other).value == (value == other_value))
    assert (wave == other).width == 1

    assert np.all((wave & 7).value == (value & 7))
    assert (wave & 7).width == 12
    assert np.all((wave | 7).value == (value | 7))
    assert (wave | 7).width == 12
    assert np.all((wave ^ 7).value == (value ^ 7))
    assert (wave ^ 7).width == 12
    assert np.all((wave == 7).value == (value == 7))
    assert (wave == 7).width == 1


def test_shift_ops():
    wave = build_waveform([1, 2, 3], width=8)
    assert np.all((wave << 2).value == np.array([4, 8, 12]))
    assert (wave << 2).width == 10
    assert np.all((wave >> 2).value == np.array([0, 0, 0]))
    assert (wave >> 2).width == 6


def test_logical_width_errors():
    wave = build_waveform([1, 2, 3], width=4)
    other = build_waveform([1, 2, 3], width=5)
    with pytest.raises(ValueError):
        _ = wave & other
    with pytest.raises(ValueError):
        _ = wave & 16


# ==========================================
# Slicing and Windowing
# ==========================================


def test_getitem_bitsel():
    wave = build_waveform([0b1011, 0b0101], width=4)
    assert np.all(wave[1].value == np.array([1, 0]))
    assert np.all(wave[3:2].value == np.array([2, 1]))


def test_getitem_errors():
    wave = build_waveform([0b1011, 0b0101], width=4)
    with pytest.raises(Exception):
        _ = wave[3:0:2]
    with pytest.raises(Exception):
        _ = wave[1:3]


def test_time_slice():
    wave = build_waveform([1, 2, 3, 4], width=8)
    # time = cycle * 10 -> [0, 10, 20, 30]

    sliced = wave.time_slice(10, 20)
    assert np.all(sliced.time == np.array([10]))
    assert np.all(sliced.value == np.array([2]))

    sliced_all = wave.time_slice(10, 30 + 1)
    assert np.all(sliced_all.time == np.array([10, 20, 30]))


def test_slice_by_index():
    wave = build_waveform([1, 2, 3, 4], width=8)

    index_slice = wave.slice(1, 2)
    assert np.all(index_slice.time == np.array([10]))
    assert np.all(index_slice.value == np.array([2]))

    index_slice2 = wave.slice(1, 3)
    assert np.all(index_slice2.time == np.array([10, 20]))
    assert np.all(index_slice2.value == np.array([2, 3]))

    # None endpoints follow Python slicing semantics
    from_start = wave.slice(2)
    assert np.all(from_start.value == np.array([3, 4]))
    to_end = wave.slice(end_index=2)
    assert np.all(to_end.value == np.array([1, 2]))
    assert wave.slice().value.shape == wave.value.shape


def test_take_by_indices():
    wave = build_waveform([1, 2, 3, 4], width=8)
    taken = wave.take([0, 2])
    assert np.all(taken.value == np.array([1, 3]))
    assert np.all(taken.cycle == np.array([0, 2]))

    with pytest.raises(TypeError):
        wave.take(np.array([True, False, True, False]))


# ==========================================
# Sampling and Filtering
# ==========================================


def test_downsample():
    wave = build_waveform([1, 2, 3, 4, 5, 6], width=8)
    sampled = wave.downsample(2)
    assert np.allclose(sampled.value, np.array([1.5, 3.5, 5.5]))
    assert sampled.width is None


def test_mask():
    wave = build_waveform([1, 2, 3, 4, 5, 6], width=8)
    masked = wave.mask(wave.value > 4)
    assert np.all(masked.value == np.array([5, 6]))


def test_mask_with_waveform():
    wave = build_waveform([1, 2, 3, 4], width=8)
    # Create a boolean mask waveform
    mask_vals = np.array([False, True, False, True], dtype=np.bool_)
    mask_wave = Waveform(
        value=mask_vals,
        cycle=wave.cycle,
        time=wave.time,
        width=1,
        signed=False,
    )
    masked = wave.mask(mask_wave)
    assert np.all(masked.value == np.array([2, 4]))


def test_filter():
    wave = build_waveform([1, 2, 3, 4, 5, 6], width=8)
    filtered = wave.filter(lambda v: v > 4)
    assert np.all(filtered.value == np.array([5, 6]))


def test_vectorized_filter():
    wave = build_waveform([1, 2, 3, 4, 5, 6], width=8)
    # vectorized_filter expects a function that takes an array and returns a boolean array
    filtered = wave.vectorized_filter(lambda x: x > 3)
    assert np.all(filtered.value == np.array([4, 5, 6]))


def test_compress():
    # compress keeps value-change points and always preserves the final sample.
    wave = build_waveform([1, 1, 2, 2, 3, 3], width=8)
    compressed = wave.compress()
    assert np.all(compressed.value == np.array([1, 2, 3, 3]))
    assert np.all(compressed.time == np.array([0, 20, 40, 50]))


def test_unique_consecutive():
    repeated = build_waveform([0, 0, 1, 1, 0, 0], width=1)
    # unique_consecutive keeps first occurrence (matches numpy behavior)
    assert np.all(repeated.unique_consecutive().value == np.array([0, 1, 0]))
    # unique_consecutive keeps first timestamp of each group
    assert np.all(repeated.unique_consecutive().time == np.array([0, 20, 40]))

    empty = build_waveform([], width=1)
    assert np.all(empty.unique_consecutive().value == np.array([]))


# ==========================================
# Mapping and Transformation
# ==========================================


def test_map():
    wave = build_waveform([1, 2, 3, 4], width=8)
    mapped = wave.map(lambda x: x + 1, width=9, signed=True)
    assert np.all(mapped.value == np.array([2, 3, 4, 5]))
    assert mapped.width == 9
    assert mapped.signed is True
    assert np.all(mapped.cycle == wave.cycle)
    assert np.all(mapped.time == wave.time)


def test_vectorized_map():
    wave = build_waveform([1, 2, 3, 4], width=8)
    squared = wave.vectorized_map(np.square, width=8, signed=False)
    assert np.all(squared.value == np.array([1, 4, 9, 16]))


# ==========================================
# Edge Detection
# ==========================================


def test_edges():
    wave = build_waveform([0, 1, 0, 1, 1, 0], width=1)
    assert np.all(wave.rising_edge().value == np.array([0, 1, 0, 1, 0, 0]))
    assert np.all(wave.falling_edge().value == np.array([0, 0, 1, 0, 0, 1]))
    assert np.array_equal(wave.rose().value, wave.rising_edge().value)
    assert np.array_equal(wave.fell().value, wave.falling_edge().value)


def test_changed_detects_any_width_value_changes():
    wave = build_waveform([3, 3, 7, 7, 1], width=4)

    changed = wave.changed()

    assert np.array_equal(changed.value, np.array([0, 0, 1, 0, 1]))
    assert np.array_equal(changed.cycle, wave.cycle)
    assert np.array_equal(changed.time, wave.time)
    assert changed.width == 1
    assert changed.signed is False


def test_any_edge_detects_both_one_bit_transitions():
    wave = build_waveform([0, 1, 1, 0, 0, 1], width=1)

    edge = wave.any_edge()

    assert np.array_equal(edge.value, np.array([0, 1, 0, 1, 0, 1]))
    assert np.array_equal(edge.value, wave.changed().value)


def test_any_edge_requires_one_bit_waveform():
    wave = build_waveform([0, 1], width=2)

    with pytest.raises(ValueError, match=r'any_edge\(\) requires a 1-bit waveform'):
        wave.any_edge()


@pytest.mark.parametrize('method', ['rose', 'fell'])
def test_systemverilog_edges_require_one_bit_waveform(method):
    with pytest.raises(ValueError, match=r'.*_edge\(\) requires a 1-bit waveform'):
        getattr(build_waveform([0, 1], width=2), method)()


@pytest.mark.parametrize('values', [[], [1]])
def test_transition_helpers_preserve_short_waveform_length(values):
    changed = build_waveform(values, width=4).changed()
    any_edge = build_waveform(values, width=1).any_edge()

    assert len(changed.value) == len(values)
    assert len(any_edge.value) == len(values)
    assert not np.any(changed.value)
    assert not np.any(any_edge.value)


def test_existing_edges_preserve_empty_waveform_length():
    wave = build_waveform([], width=1)

    assert len(wave.rising_edge().value) == 0
    assert len(wave.falling_edge().value) == 0


# ==========================================
# Bit Operations
# ==========================================


def test_bit_count():
    value = np.array([1, 2, 3, 4, 2**32 - 1], dtype=np.uint64)
    wave = build_waveform(value, width=64)
    assert np.all(wave.bit_count().value == np.array([1, 1, 2, 1, 32]))
    assert np.all(wave[1].value == np.array([0, 1, 1, 0, 1]))
    assert np.all(wave[2:1].value == np.array([0, 1, 1, 2, 3]))


def test_bit_count_wide():
    wide_values = np.array([0, (1 << 65) + 3], dtype=np.object_)
    wide_wave = build_waveform(wide_values, width=128)
    assert np.all(wide_wave.bit_count().value == np.array([0, 3]))
    assert np.all(wide_wave[68:66].value == np.array([0, 0]))

    wide_values_2 = np.array([1 << 70, (1 << 80) + 3], dtype=np.object_)
    wide_wave_2 = build_waveform(wide_values_2, width=96)
    assert np.all(wide_wave_2.bit_count().value == np.array([1, 3]))


def test_systemverilog_population_count_helpers():
    wave = build_waveform([0, 1, 3, 8], width=4)

    assert np.array_equal(wave.countones().value, np.array([0, 1, 2, 1]))
    assert np.array_equal(wave.countbits(1).value, np.array([0, 1, 2, 1]))
    assert np.array_equal(wave.countbits(0).value, np.array([4, 3, 2, 3]))
    assert np.array_equal(wave.countbits(True).value, wave.countbits(1).value)
    assert np.array_equal(wave.countbits(False).value, wave.countbits(0).value)
    assert wave.countbits(0).width == 64
    assert wave.countbits(0).signed is False

    wide = build_waveform([0, (1 << 70) + 3], width=128)
    assert np.array_equal(wide.countones().value, np.array([0, 3]))
    assert np.array_equal(wide.countbits(0).value, np.array([128, 125]))


@pytest.mark.parametrize('value', [-1, 2, 'x'])
def test_countbits_rejects_non_bit_values(value):
    with pytest.raises(ValueError, match=r'countbits\(\) requires value 0 or 1'):
        build_waveform([0], width=1).countbits(value)


def test_countbits_requires_known_width():
    wave = Waveform(np.array([0, 1]), np.array([0, 1]), np.array([0, 10]))

    with pytest.raises(ValueError, match='width is None'):
        wave.countbits(0)


def test_systemverilog_predicate_helpers():
    wave = build_waveform([0, 1, 3, 8], width=4)

    assert np.array_equal(wave.onehot().value, np.array([0, 1, 0, 1]))
    assert np.array_equal(wave.onehot0().value, np.array([1, 1, 0, 1]))
    assert wave.onehot().width == 1
    assert wave.onehot().signed is False


def test_stable_uses_offline_two_state_semantics():
    wave = build_waveform([3, 3, 7, 7, 1], width=4)

    stable = wave.stable()
    assert np.array_equal(stable.value, np.array([1, 1, 0, 1, 0]))
    assert np.array_equal(stable.cycle, wave.cycle)
    assert np.array_equal(stable.time, wave.time)
    assert stable.width == 1
    assert stable.signed is False
    assert len(build_waveform([], width=1).stable().value) == 0


def test_split_concat_merge():
    # Split and Concat
    value = np.array([1, 2, 3], dtype=np.uint64)
    widths = [4, 6, 5]
    waves = [build_waveform(value + offset, width=w) for offset, w in zip([0, 5, 9], widths)]
    concat = Waveform.concatenate(waves)
    split = concat.split_bits(widths, padding=False)
    for original, extracted in zip(waves, split):
        assert np.all(original.value == extracted.value)

    # Wide Split and Concat
    object_value = np.array([1, 2, 3], dtype=np.object_)
    object_waves = [
        build_waveform(object_value + offset, width=w) for offset, w in zip([0, 3, 7], widths)
    ]
    object_concat = Waveform.concatenate(object_waves)
    object_split = object_concat.split_bits(widths, padding=False)
    for original, extracted in zip(object_waves, object_split):
        assert np.all(original.value == extracted.value)

    # Merge
    merged = Waveform.merge(
        [waves[0], waves[1]],
        lambda values: values[0] + values[1],
        width=16,
        signed=False,
    )
    assert np.all(merged.value == waves[0].value + waves[1].value)
    assert merged.width == 16


def test_split_bits_errors():
    wave = build_waveform([1, 2, 3], width=10)
    with pytest.raises(Exception):
        _ = wave.split_bits(3, padding=False)
    with pytest.raises(Exception):
        _ = wave.split_bits([3, 4], padding=False)


# ==========================================
# Type Conversion
# ==========================================


def test_signed_conversion():
    wave = build_waveform([0, 7, 8, 15], width=4, signed=False)
    signed_wave = wave.as_signed()
    assert np.all(signed_wave.value == np.array([0, 7, -8, -1]))
    unsigned_wave = signed_wave.as_unsigned()
    assert np.all(unsigned_wave.value == np.array([0, 7, 8, 15]))

    # Idempotent checks
    unsigned_wave_2 = build_waveform([1, 2, 3], width=8, signed=False)
    assert np.all(unsigned_wave_2.as_unsigned().value == unsigned_wave_2.value)
    signed_wave_2 = build_waveform([1, 2, 3], width=8, signed=True)
    assert np.all(signed_wave_2.as_signed().value == signed_wave_2.value)


def test_signal_synchronization():
    wave = build_waveform([1, 2, 3], width=8, signed=False)

    # width and signed are now direct fields; signal is None for built waveforms
    assert wave.width == 8
    assert wave.signed is False
    assert wave.signal is None

    # Modify via Waveform property
    wave.width = 16
    assert wave.width == 16

    wave.signed = True
    assert wave.signed is True


# ==========================================
# Relative Time Access
# ==========================================


def test_relative_forward():
    """Test relative() with positive offset (looking into future)."""
    wave = build_waveform([1, 2, 3, 4, 5], width=8)

    # Default pad='repeat' - same length
    result = wave.relative(1)
    assert np.all(result.value == np.array([2, 3, 4, 5, 5]))
    assert len(result.value) == 5

    # Forward by 2
    result = wave.relative(2)
    assert np.all(result.value == np.array([3, 4, 5, 5, 5]))


def test_relative_backward():
    """Test relative() with negative offset (looking into past)."""
    wave = build_waveform([1, 2, 3, 4, 5], width=8)

    # Default pad='repeat' - same length
    result = wave.relative(-1)
    assert np.all(result.value == np.array([1, 1, 2, 3, 4]))
    assert len(result.value) == 5

    # Backward by 2
    result = wave.relative(-2)
    assert np.all(result.value == np.array([1, 1, 1, 2, 3]))


def test_relative_zero_offset():
    """Test relative(0) returns a copy."""
    wave = build_waveform([1, 2, 3], width=8)
    result = wave.relative(0)
    assert np.all(result.value == wave.value)
    assert result is not wave


def test_relative_pad_repeat():
    """Test relative() with pad='repeat'."""
    wave = build_waveform([1, 2, 3, 4, 5], width=8)

    # Forward - result[i] = original[i+1], pad end with last value
    result = wave.relative(1, pad='repeat')
    assert np.all(result.value == np.array([2, 3, 4, 5, 5]))
    assert len(result.value) == len(wave.value)

    # Forward by 2
    result = wave.relative(2, pad='repeat')
    assert np.all(result.value == np.array([3, 4, 5, 5, 5]))

    # Backward - result[i] = original[i-1], pad start with first value
    result = wave.relative(-1, pad='repeat')
    assert np.all(result.value == np.array([1, 1, 2, 3, 4]))

    # Backward by 2 - first 2 positions padded
    result = wave.relative(-2, pad='repeat')
    assert np.all(result.value == np.array([1, 1, 1, 2, 3]))


def test_relative_pad_value():
    """Test relative() with pad='value'."""
    wave = build_waveform([1, 2, 3, 4, 5], width=8)

    # Forward - pad end with 0
    result = wave.relative(1, pad='value', pad_value=0)
    assert np.all(result.value == np.array([2, 3, 4, 5, 0]))

    # Backward - pad start with 99
    result = wave.relative(-1, pad='value', pad_value=99)
    assert np.all(result.value == np.array([99, 1, 2, 3, 4]))


def test_relative_pad_value_string():
    """Test relative() with string pad_value for string-typed signals."""
    value = np.array(['a', 'b', 'c', 'd'], dtype=object)
    cycle = np.arange(len(value))
    time = cycle * 10
    wave = Waveform(value, cycle=cycle, time=time, width=None, signed=False)

    result = wave.relative(1, pad='value', pad_value='X')
    assert np.all(result.value == np.array(['b', 'c', 'd', 'X'], dtype=object))

    result = wave.relative(-1, pad='value', pad_value='UNK')
    assert np.all(result.value == np.array(['UNK', 'a', 'b', 'c'], dtype=object))


def test_relative_errors():
    """Test relative() error conditions."""
    wave = build_waveform([1, 2, 3], width=8)

    with pytest.raises(ValueError, match='pad must be'):
        wave.relative(1, pad='invalid')

    with pytest.raises(ValueError, match='pad_value is required'):
        wave.relative(1, pad='value')


def test_relative_empty():
    """Test relative() on empty waveform."""
    wave = build_waveform([], width=8)
    result = wave.relative(1)
    assert len(result.value) == 0


def test_relative_offset_exceeds_length():
    """Test relative() when abs(offset) >= len(value)."""
    wave = build_waveform([1, 2, 3], width=8)

    # offset == length: all padded
    result = wave.relative(3, pad='repeat')
    assert np.all(result.value == np.array([3, 3, 3]))

    result = wave.relative(-3, pad='repeat')
    assert np.all(result.value == np.array([1, 1, 1]))

    # offset > length: all padded
    result = wave.relative(5, pad='repeat')
    assert np.all(result.value == np.array([3, 3, 3]))

    result = wave.relative(-5, pad='repeat')
    assert np.all(result.value == np.array([1, 1, 1]))

    # Same with pad='value'
    result = wave.relative(5, pad='value', pad_value=0)
    assert np.all(result.value == np.array([0, 0, 0]))

    result = wave.relative(-5, pad='value', pad_value=99)
    assert np.all(result.value == np.array([99, 99, 99]))


def test_relative_preserves_clock_time():
    """Test that relative() preserves clock and time arrays unchanged."""
    wave = build_waveform([1, 2, 3, 4, 5], width=8)

    result = wave.relative(2)
    assert np.array_equal(result.cycle, wave.cycle)
    assert np.array_equal(result.time, wave.time)

    result = wave.relative(-2)
    assert np.array_equal(result.cycle, wave.cycle)
    assert np.array_equal(result.time, wave.time)


def test_relative_preserves_dtype():
    """Test that relative() preserves value array dtype."""
    wave = build_waveform([1, 2, 3, 4, 5], width=8)
    result = wave.relative(1)
    assert result.value.dtype == wave.value.dtype


def test_ahead_back():
    """Test ahead() and back() convenience methods."""
    wave = build_waveform([1, 2, 3, 4, 5], width=8)

    # ahead() with default n=1, pad='repeat'
    result = wave.ahead()
    assert np.all(result.value == np.array([2, 3, 4, 5, 5]))

    # ahead(2) should equal relative(2)
    result = wave.ahead(2)
    expected = wave.relative(2)
    assert np.all(result.value == expected.value)

    # back() with default n=1, pad='repeat'
    result = wave.back()
    assert np.all(result.value == np.array([1, 1, 2, 3, 4]))

    # back(2) should equal relative(-2)
    result = wave.back(2)
    expected = wave.relative(-2)
    assert np.all(result.value == expected.value)

    # ahead/back with pad='value'
    result = wave.ahead(pad='value', pad_value=0)
    assert np.all(result.value == np.array([2, 3, 4, 5, 0]))

    result = wave.back(pad='value', pad_value=99)
    assert np.all(result.value == np.array([99, 1, 2, 3, 4]))

    assert np.array_equal(wave.past().value, wave.back().value)
    assert np.array_equal(wave.past(2).value, wave.back(2).value)
    assert np.array_equal(
        wave.past(pad='value', pad_value=99).value,
        wave.back(pad='value', pad_value=99).value,
    )


def test_rising_edge_with_ahead():
    """Test rising edge detection using ahead()."""
    wave = build_waveform([0, 0, 1, 1, 0, 1], width=1)

    # Rising edge: current is 0, next is 1
    # wave = [0, 0, 1, 1, 0, 1]
    # wave.ahead() = [0, 1, 1, 0, 1, 1]
    # wave == 0 = [1, 1, 0, 0, 1, 0]
    # rising = [0, 1, 0, 0, 1, 0]
    rising = (wave == 0) & wave.ahead()
    assert np.all(rising.value == np.array([0, 1, 0, 0, 1, 0]))


def test_relative_preserves_metadata():
    """Test that relative() preserves width metadata."""
    wave = build_waveform([1, 2, 3, 4, 5], width=8)

    result = wave.ahead()
    assert result.width == 8
    # Operations return waveforms with signal=None
    assert result.signal is None


# ==========================================
# Relational Comparisons
# ==========================================


def test_relational_comparison_waveform_and_scalar():
    wave = build_waveform([1, 2, 3], width=8)

    for result in (wave < 2, wave <= 2, wave > 2, wave >= 2):
        assert result.width == 1
        assert result.signed is False
        assert np.array_equal(result.cycle, wave.cycle)
        assert np.array_equal(result.time, wave.time)

    assert np.array_equal((wave < 2).value, np.array([1, 0, 0]))
    assert np.array_equal((wave <= 2).value, np.array([1, 1, 0]))
    assert np.array_equal((wave > 2).value, np.array([0, 0, 1]))
    assert np.array_equal((wave >= 2).value, np.array([0, 1, 1]))


def test_relational_comparison_waveform_operands_and_reverse_scalars():
    wave = build_waveform([1, 2, 3], width=8)
    other = build_waveform([2, 2, 2], width=8)

    assert np.array_equal((wave < other).value, np.array([1, 0, 0]))
    assert np.array_equal((wave <= other).value, np.array([1, 1, 0]))
    assert np.array_equal((wave > other).value, np.array([0, 0, 1]))
    assert np.array_equal((wave >= other).value, np.array([0, 1, 1]))
    assert np.array_equal((2 < wave).value, np.array([0, 0, 1]))
    assert np.array_equal((2 <= wave).value, np.array([0, 1, 1]))
    assert np.array_equal((2 > wave).value, np.array([1, 0, 0]))
    assert np.array_equal((2 >= wave).value, np.array([1, 1, 0]))


def test_relational_comparison_signedness_mismatch():
    signed = build_waveform([-1, 0, 1], width=8, signed=True)
    unsigned = build_waveform([1, 2, 3], width=8, signed=False)

    with pytest.raises(ValueError, match='signedness mismatch'):
        _ = signed < unsigned
    with pytest.raises(ValueError, match='signedness mismatch'):
        _ = signed <= unsigned
    with pytest.raises(ValueError, match='signedness mismatch'):
        _ = signed > unsigned
    with pytest.raises(ValueError, match='signedness mismatch'):
        _ = signed >= unsigned


# ==========================================
# Integer Results
# ==========================================


def test_integer_values_wrap_to_width():
    assert (build_waveform([1, 2, 3], width=4) - 3).value.tolist() == [14, 15, 0]
    assert build_waveform([255, -1], width=4, signed=True).value.tolist() == [-1, -1]
    wide = build_waveform(np.array([2**70 + 5, -1], dtype=object), width=70)
    assert wide.value.tolist() == [5, 2**70 - 1]


def test_as_signed_and_as_unsigned_at_64_bits():
    wave = build_waveform(np.array([2**63, 1], dtype=np.uint64), width=64)
    assert wave.as_signed().value.tolist() == [-(2**63), 1]
    assert wave.as_signed().as_unsigned().value.tolist() == [2**63, 1]


def test_signed_bitwise_ops():
    wave = build_waveform([-1, 2, -3], width=4, signed=True)
    assert ((wave | 1).signed, (wave | 1).value.tolist()) == (True, [-1, 3, -3])
    assert (wave & 0b0110).value.tolist() == [6, 2, 4]
    assert (wave ^ wave).value.tolist() == [0, 0, 0]
    assert ((~wave).signed, (~wave).value.tolist()) == (True, [0, -3, 2])


def test_signed_bit_selection_and_bit_count():
    wave = build_waveform([-1, 2, -3], width=4, signed=True)
    assert wave[1:0].value.tolist() == [3, 2, 1]
    assert wave[3].value.tolist() == [1, 0, 1]
    assert wave.bit_count().value.tolist() == [4, 1, 3]
    wide = build_waveform(np.array([-1], dtype=object), width=70, signed=True)
    assert wide.bit_count().value.tolist() == [70]


def test_reflected_shift_and_power():
    wave = build_waveform([0, 1, 3], width=4)
    assert (8 >> wave).value.tolist() == [8, 4, 1]
    assert (100 >> wave).value.tolist() == [100, 50, 12]
    assert (8 << wave).value.tolist() == [8, 16, 64]
    assert (2**wave).value.tolist() == [1, 2, 8]


def test_map_result_dtype_follows_all_results():
    wave = build_waveform([1, 2, 3], width=8)
    assert wave.map(lambda v: 1 if v == 1 else 0.5).value.tolist() == [1.0, 0.5, 0.5]
    wide = wave.map(lambda v: 1 if v == 1 else 1 << 70, width=72)
    assert wide.value.tolist() == [1, 1 << 70, 1 << 70]


def test_full_like():
    ref = build_waveform([10, 20, 30], width=8)

    ones = Waveform.full_like(ref, 1)
    assert ones.value.tolist() == [1, 1, 1]
    assert ones.width is None
    assert ones.signed is False
    assert np.array_equal(ones.cycle, ref.cycle)
    assert np.array_equal(ones.time, ref.time)
    assert ones.cycle is not ref.cycle
    assert ones.time is not ref.time

    sized = Waveform.full_like(ref, 1, width=1)
    assert (sized.width, sized.signed, sized.value.dtype) == (1, False, np.uint64)
    assert sized.value.tolist() == [1, 1, 1]

    signed_neg = Waveform.full_like(ref, -1, width=8, signed=True)
    assert (signed_neg.width, signed_neg.signed, signed_neg.value.dtype) == (8, True, np.int64)
    assert signed_neg.value.tolist() == [-1, -1, -1]

    floats = Waveform.full_like(ref, 1.5)
    assert floats.width is None
    assert floats.value.tolist() == [1.5, 1.5, 1.5]

    wide_val = 1 << 80
    wide = Waveform.full_like(ref, wide_val, width=81)
    assert (wide.width, wide.value.dtype) == (81, np.object_)
    assert wide.value.tolist() == [wide_val, wide_val, wide_val]

    empty_ref = build_waveform([], width=8)
    empty_const = Waveform.full_like(empty_ref, 1, width=1)
    assert len(empty_const.value) == 0
    assert empty_const.width == 1
