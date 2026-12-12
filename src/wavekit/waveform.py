from __future__ import annotations

from collections import Counter
from collections.abc import Hashable
from typing import Any, Callable, Literal, Union, cast

import numpy as np
import numpy.typing as npt

from .expression import expression_function
from .readers.hierarchy import Signal


class Waveform:
    """A clock-synchronised, numpy-backed time series of a hardware signal.

    Every ``Waveform`` is a triple of parallel numpy arrays of equal length:

    * ``value``  — signal values sampled on every clock edge.
    * ``cycle``  — absolute sampling-edge number counted from the first selected
      edge in the waveform file (which is cycle 0).
    * ``time``   — simulation timestamp (in the file's native time unit) of
      each sample.

    These three arrays are always kept in sync; any operation that filters or
    transforms values also transforms the corresponding ``cycle`` and ``time``
    entries so positional alignment is preserved.

    The convenience property ``data`` returns them as a single numpy record
    array with fields ``("time", "cycle", "value")`` for easy pandas / numpy
    interop.

    ``width`` and ``signed`` are direct fields on ``Waveform``.  ``signal`` is
    an optional ``Signal`` that is set only when the
    waveform was loaded directly from a reader.

    Bit-width rules
    ---------------
    * Widths ≤ 64 bits are stored as ``np.int64`` (signed) or ``np.uint64``
      (unsigned).
    * Widths > 64 bits are stored as Python ``object`` arrays (arbitrary
      precision integers).
    * Arithmetic operators automatically infer a result width (e.g. addition
      widens by 1 bit; multiplication sums both widths).  Width inference is
      capped at 64 bits for integer types.
    * Two ``Waveform`` operands **must have the same signedness**; mixing
      signed and unsigned raises ``ValueError``.

    Typical usage
    -------------
    Waveforms are normally created by a ``Reader``,
    not constructed directly.

        with VcdReader("sim.vcd") as r:
            data = r.load_waveform("tb.dut.data[7:0]", clock="tb.clk")
            valid = r.load_waveform("tb.dut.valid", clock="tb.clk")

        valid_data = data.mask(valid == 1)
        print(valid_data.value)
    """

    WaveformOrScalar = Union['Waveform', int, float]

    def __init__(
        self,
        value: npt.NDArray[Any],
        cycle: npt.NDArray[np.number],
        time: npt.NDArray[np.number],
        width: int | None = None,
        signed: bool = False,
        signal: Signal | None = None,
    ):
        self.cycle: npt.NDArray[np.number] = cycle
        self.time: npt.NDArray[np.number] = time
        self.width: int | None = width
        self.signed: bool = signed
        self.signal: Signal | None = signal

        if width is None:
            self.value = value
        elif width > 64:
            mask, sign = (1 << width) - 1, 1 << (width - 1)
            items = [int(v) & mask for v in value.tolist()]
            self.value = np.array(
                [v - (sign << 1) if signed and v & sign else v for v in items], dtype=np.object_
            )
        else:
            if value.dtype == np.object_:
                bits = np.array([int(v) & 0xFFFF_FFFF_FFFF_FFFF for v in value.tolist()], np.uint64)
            else:
                bits = value.astype(np.uint64)
            if width < 64:
                bits &= np.uint64((1 << width) - 1)
            if signed:
                msb = np.uint64(1 << (width - 1))
                bits = (bits ^ msb) - msb
            self.value = bits.view(np.int64) if signed else bits

    @property
    def clock(self) -> npt.NDArray[np.number]:
        """Alias of ``cycle``.

        .. deprecated:: 0.8
            Use ``cycle`` instead.
        """
        return self.cycle

    @property
    def data(self) -> Any:
        """Return value/cycle/time as a single numpy record array.

        Fields: ``"time"`` (simulation timestamp), ``"cycle"`` (edge counter),
        ``"value"`` (signal value).  Useful for pandas conversion or bulk numpy
        operations that need all three columns together.
        """
        return cast(
            Any,
            np.rec.fromarrays(
                cast(Any, [self.time, self.cycle, self.value]),
                names=cast(Any, 'time,cycle,value'),
            ),
        )

    def _format_data_table(self, max_rows: int = 10) -> str:
        """Format the data recarray as an aligned text table with truncation."""
        n = len(self.value)
        cols = ['time', 'cycle', 'value']
        col_data = [self.time, self.cycle, self.value]

        str_cols: list[list[str]] = []
        for arr in col_data:
            str_cols.append([str(v) for v in arr])

        widths = [len(c) for c in cols]
        for col in str_cols:
            for cell in col:
                widths = [max(w, len(cell)) for w in widths]

        def fmt_row(cells: list[str]) -> str:
            return '  '.join(c.rjust(w) for c, w in zip(cells, widths))

        lines = [fmt_row(cols)]
        if n <= max_rows:
            for i in range(n):
                lines.append(fmt_row([str_cols[j][i] for j in range(len(cols))]))
        else:
            head = max_rows // 2
            tail = max_rows - head
            for i in range(head):
                lines.append(fmt_row([str_cols[j][i] for j in range(len(cols))]))
            dot_row = fmt_row(['...' for _ in cols])
            lines.append(dot_row)
            for i in range(n - tail, n):
                lines.append(fmt_row([str_cols[j][i] for j in range(len(cols))]))

        return '\n'.join(lines)

    def __str__(self) -> str:
        parts = [f'width={self.width}', f'signed={self.signed}', f'len={len(self.value)}']
        if self.signal is not None:
            parts.append(f"signal='{self.signal.full_name}'")
        return f'Waveform({", ".join(parts)})\n{self._format_data_table()}'

    __repr__ = __str__

    def unique_consecutive(self) -> Waveform:
        """Remove consecutive duplicate values.

        Equivalent to run-length deduplication: each run of equal consecutive
        values is represented by its first sample. This matches the usual
        ``unique_consecutive`` semantics and is useful when only the sequence of
        observed values matters.

        Returns
        -------
        Waveform
            A new waveform with consecutive duplicate values removed. The final
            timestamp may be dropped when the last value spans multiple samples.
        """
        if len(self.value) <= 1:
            return self.copy()
        mask = np.concatenate(([True], np.diff(self.value) != 0))
        return self.take(np.where(mask)[0])

    def compress(self) -> Waveform:
        """Compact a waveform while preserving value changes and the final sample.

        This removes redundant samples inside each stable run, but keeps the
        first sample of each value run and always keeps the final sample. The
        result still records both where values change and where the original
        sampled window ends.

        Use this when reducing waveform size for display, export, or quick
        inspection without losing the final sample.

        Returns
        -------
        Waveform
            A compacted waveform. It may still contain one repeated final value
            when the last stable run has more than one sample, because the final
            sample is preserved intentionally.
        """
        if len(self.value) <= 1:
            return self.copy()
        mask = np.concatenate(([True], np.diff(self.value) != 0))
        mask[-1] = True
        return self.take(np.where(mask)[0])

    def vectorized_filter(
        self,
        func: Callable[[npt.NDArray[Any]], npt.NDArray[np.bool_]],
    ) -> Waveform:
        """Return a new Waveform keeping only the samples where *func* returns True.

        *func* receives the entire ``value`` array at once and must return a
        boolean array of the same length.  Prefer this over ``filter()`` for
        performance-critical paths.

        Parameters
        ----------
        func:
            Vectorized callable: ``(NDArray) -> NDArray[bool]``.
        """
        mask = func(self.value)
        return self.mask(mask)

    def filter(self, condition: Callable[[Any], bool]) -> Waveform:
        """Return a new Waveform keeping only the samples that satisfy *condition*.

        *condition* is called once per sample value (scalar, not vectorized).
        For large waveforms prefer ``vectorized_filter()``.

        Parameters
        ----------
        condition:
            A callable that accepts a single value and returns ``bool``.

        Example
        -------

            non_zero = wave.filter(lambda v: v != 0)
        """
        mask = np.vectorize(condition)(self.value)
        return self.mask(mask)

    def mask(self, mask: npt.NDArray[np.bool_] | Waveform) -> Waveform:
        """Return a new Waveform keeping only the samples where *mask* is True.

        Parameters
        ----------
        mask:
            Either a boolean ``np.ndarray`` or a 1-bit ``Waveform``
            (``width == 1`` or ``dtype == bool``).  Must have the same length
            as ``self``.

        Raises
        ------
        TypeError:
            If *mask* is a Waveform with width != 1, or is not a boolean array.

        Example
        -------

            valid_data = data.mask(valid == 1)   # keep only cycles where valid is high
        """
        if isinstance(mask, Waveform):
            if not (mask.width == 1 or mask.value.dtype == np.bool_):
                raise TypeError('mask requires waveform with width 1 or boolean dtype')
            mask = mask.value.astype(np.bool_)
        if not isinstance(mask, np.ndarray) or mask.dtype != np.bool_:
            raise TypeError('mask requires boolean numpy array')
        return Waveform(
            value=self.value[mask],
            cycle=self.cycle[mask],
            time=self.time[mask],
            width=self.width,
            signed=self.signed,
        )

    def copy(self) -> Waveform:
        """Return a deep copy of this waveform.

        Returns
        -------
        Waveform
            New waveform with copied ``value``, ``cycle``, and ``time`` arrays and
            the same ``width`` / ``signed`` metadata.
        """
        return self.vectorized_map(lambda x: np.copy(x), width=self.width, signed=self.signed)

    @expression_function
    def as_signed(self) -> Waveform:
        """Reinterpret the unsigned bit pattern as a two's-complement signed integer.

        Raises ``ValueError`` if ``width`` is unknown (``None``).
        Returns a copy if the waveform is already signed.
        """
        if self.signed:
            return self.copy()
        if self.width is None:
            raise ValueError('width is None')
        return self.vectorized_map(lambda x: x, width=self.width, signed=True)

    @expression_function
    def as_unsigned(self) -> Waveform:
        """Reinterpret the signed value as an unsigned bit pattern.

        Raises ``ValueError`` if ``width`` is unknown (``None``).
        Returns a copy if the waveform is already unsigned.
        """
        if not self.signed:
            return self.copy()
        if self.width is None:
            raise ValueError('width is None')
        return self.vectorized_map(lambda x: x, width=self.width, signed=False)

    def _check_sign(self, other: WaveformOrScalar):
        if isinstance(other, Waveform) and self.signed != other.signed:
            raise ValueError('signedness mismatch')

    def _check_arithmetic_op_width(self, other: WaveformOrScalar):
        if self.width is not None and self.width > 64:
            raise ValueError('width too large')

        if isinstance(other, Waveform) and other.width is not None and other.width > 64:
            raise ValueError('width too large')

    def _infer_arithmetic_op_width(
        self,
        width_supplier: Callable[[], int | None],
    ) -> int | None:
        inferred_width = width_supplier()
        if inferred_width is None:
            return None
        return min(inferred_width, 64)

    @staticmethod
    def _get_width(other: WaveformOrScalar) -> int | None:
        if isinstance(other, Waveform):
            return other.width
        elif isinstance(other, int):
            return int.bit_length(other)
        elif isinstance(other, float):
            return None
        else:
            raise ValueError('unsupported type')

    def _optional_max_width(self, other: WaveformOrScalar) -> int | None:
        other_width = self._get_width(other)
        if self.width is None or other_width is None:
            return None
        return max(self.width, other_width)

    @staticmethod
    def _get_value(other: WaveformOrScalar) -> Any:
        if isinstance(other, Waveform):
            return other.value
        else:
            return other

    def __add__(self, other: WaveformOrScalar) -> Waveform:
        self._check_sign(other)
        self._check_arithmetic_op_width(other)

        def inferred_width() -> int | None:
            max_width = self._optional_max_width(other)
            if max_width is None:
                return None
            return max_width + 1

        new_width = self._infer_arithmetic_op_width(inferred_width)
        other_value = self._get_value(other)

        return self.vectorized_map(
            lambda x: x + other_value,
            width=new_width,
            signed=self.signed,
        )

    def __radd__(self, other: WaveformOrScalar) -> Waveform:
        return self.__add__(other)

    def __sub__(self, other: WaveformOrScalar) -> Waveform:
        self._check_sign(other)

        def inferred_width() -> int | None:
            return self._optional_max_width(other)

        new_width = self._infer_arithmetic_op_width(inferred_width)
        other_value = self._get_value(other)

        return self.vectorized_map(
            lambda x: x - other_value,
            width=new_width,
            signed=self.signed,
        )

    def __rsub__(self, other: WaveformOrScalar) -> Waveform:
        self._check_sign(other)

        def inferred_width() -> int | None:
            return self._optional_max_width(other)

        new_width = self._infer_arithmetic_op_width(inferred_width)
        other_value = self._get_value(other)

        return self.vectorized_map(
            lambda x: other_value - x,
            width=new_width,
            signed=self.signed,
        )

    def __mul__(self, other: WaveformOrScalar) -> Waveform:
        self._check_sign(other)

        def inferred_width() -> int | None:
            other_width = self._get_width(other)
            if self.width is None or other_width is None:
                return None
            return self.width + other_width

        new_width = self._infer_arithmetic_op_width(inferred_width)
        other_value = self._get_value(other)

        return self.vectorized_map(
            lambda x: x * other_value,
            width=new_width,
            signed=self.signed,
        )

    def __rmul__(self, other: WaveformOrScalar) -> Waveform:
        return self.__mul__(other)

    def __truediv__(self, other: WaveformOrScalar) -> Waveform:
        self._check_sign(other)
        new_value = self.value / self._get_value(other)

        return Waveform(
            value=new_value,
            cycle=self.cycle,
            time=self.time,
            width=None,
            signed=self.signed,
        )

    def __rtruediv__(self, other: WaveformOrScalar) -> Waveform:
        self._check_sign(other)
        new_value = self._get_value(other) / self.value

        return Waveform(
            value=new_value,
            cycle=self.cycle,
            time=self.time,
            width=None,
            signed=self.signed,
        )

    def __floordiv__(self, other: WaveformOrScalar) -> Waveform:
        self._check_sign(other)
        new_width = self._infer_arithmetic_op_width(lambda: self.width)
        new_value = self.value // self._get_value(other)

        return Waveform(
            value=new_value,
            cycle=self.cycle,
            time=self.time,
            width=new_width,
            signed=self.signed,
        )

    def __rfloordiv__(self, other: WaveformOrScalar) -> Waveform:
        self._check_sign(other)
        new_width = self._infer_arithmetic_op_width(lambda: self._get_width(other))
        new_value = self._get_value(other) // self.value

        return Waveform(
            value=new_value,
            cycle=self.cycle,
            time=self.time,
            width=new_width,
            signed=self.signed,
        )

    def __mod__(self, other: WaveformOrScalar) -> Waveform:
        self._check_sign(other)
        new_width = self._infer_arithmetic_op_width(lambda: self.width)

        new_value = self.value % self._get_value(other)

        return Waveform(
            value=new_value,
            cycle=self.cycle,
            time=self.time,
            width=new_width,
            signed=self.signed,
        )

    def __rmod__(self, other: WaveformOrScalar) -> Waveform:
        self._check_sign(other)
        new_width = self._infer_arithmetic_op_width(lambda: self._get_width(other))

        new_value = self._get_value(other) % self.value

        return Waveform(
            value=new_value,
            cycle=self.cycle,
            time=self.time,
            width=new_width,
            signed=self.signed,
        )

    def __pow__(self, other: WaveformOrScalar) -> Waveform:
        self._check_sign(other)
        new_width = self._infer_arithmetic_op_width(lambda: 64)

        new_value = self.value ** self._get_value(other)

        return Waveform(
            value=new_value,
            cycle=self.cycle,
            time=self.time,
            width=new_width,
            signed=self.signed,
        )

    def __rpow__(self, other: int) -> Waveform:
        return self._broadcast(other) ** self

    def _broadcast(self, scalar: int) -> Waveform:
        width = max(scalar.bit_length() + self.signed, 1)
        return Waveform(np.full(len(self.value), scalar), self.cycle, self.time, width, self.signed)

    def _check_logical_op_type(self, other):
        if self.value.dtype not in (np.int64, np.uint64, np.object_):
            raise TypeError('Can only perform logical operations on 64-bit integers')

        if isinstance(other, Waveform):
            if other.value.dtype not in (np.int64, np.uint64, np.object_):
                raise TypeError('Can only perform logical operations on 64-bit integers')
        elif isinstance(other, float):
            raise TypeError('Can only perform logical operations on 64-bit integers')

    def _infer_logical_op_width(
        self,
        other: WaveformOrScalar,
        inferred_width: int | None = None,
    ) -> int:
        if inferred_width is not None:
            return inferred_width

        if isinstance(other, Waveform):
            if self.width is None or other.width is None:
                raise ValueError('width mismatch: None')
            if self.width != other.width:
                raise ValueError(f'width mismatch: {self.width} and {other.width}')
            return self.width
        if isinstance(other, float):
            raise TypeError('Can only perform logical operations on 64-bit integers')
        if self.width is None:
            raise ValueError('width mismatch: None')
        if self.width < int.bit_length(other):
            raise ValueError(f'width mismatch: {self.width} and {other}')
        return self.width

    def __lshift__(self, other: WaveformOrScalar) -> Waveform:
        self._check_sign(other)
        self._check_logical_op_type(other)
        if isinstance(other, float):
            raise TypeError('Can only perform logical operations on 64-bit integers')
        base_width = self.width or 0
        if isinstance(other, Waveform):
            if other.width is None:
                raise ValueError('width mismatch: None')
            shift_width = 1 << other.width
        else:
            shift_width = other
        new_width = self._infer_logical_op_width(
            other,
            inferred_width=base_width + shift_width,
        )

        new_value = (
            self.value.astype(np.object_) if new_width > 64 else self.value
        ) << self._get_value(other)

        return Waveform(
            value=new_value,
            cycle=self.cycle,
            time=self.time,
            width=new_width,
            signed=self.signed,
        )

    def __rlshift__(self, other: int) -> Waveform:
        return self._broadcast(other) << self

    def __rshift__(self, other: WaveformOrScalar) -> Waveform:
        self._check_sign(other)
        self._check_logical_op_type(other)
        if isinstance(other, float):
            raise TypeError('Can only perform logical operations on 64-bit integers')

        if isinstance(other, Waveform):
            new_width = self.width
        else:
            new_width = self._infer_logical_op_width(
                other,
                inferred_width=max((self.width or 0) - other, 0),
            )

        new_value = self.value >> self._get_value(other)

        return Waveform(
            value=new_value,
            cycle=self.cycle,
            time=self.time,
            width=new_width,
            signed=self.signed,
        )

    def __rrshift__(self, other: int) -> Waveform:
        return self._broadcast(other) >> self

    def __and__(self, other: WaveformOrScalar) -> Waveform:
        self._check_sign(other)
        new_width = self._infer_logical_op_width(other)
        other_value = self._get_value(other)
        return self.vectorized_map(
            lambda x: x & other_value,
            width=new_width,
            signed=self.signed,
        )

    def __rand__(self, other: WaveformOrScalar) -> Waveform:
        return self.__and__(other)

    def __or__(self, other: WaveformOrScalar, width: int = None) -> Waveform:
        self._check_sign(other)
        new_width = self._infer_logical_op_width(other)
        other_value = self._get_value(other)
        return self.vectorized_map(lambda x: x | other_value, width=new_width, signed=self.signed)

    def __ror__(self, other: WaveformOrScalar, width: int = None) -> Waveform:
        return self.__or__(other, width)

    def __xor__(self, other: WaveformOrScalar, width: int = None) -> Waveform:
        self._check_sign(other)
        new_width = self._infer_logical_op_width(other)
        other_value = self._get_value(other)
        return self.vectorized_map(
            lambda x: x ^ other_value,
            width=new_width,
            signed=self.signed,
        )

    def __rxor__(self, other: WaveformOrScalar, width: int = None) -> Waveform:
        return self.__xor__(other, width)

    def __invert__(self, width: int = None) -> Waveform:
        if self.width is None:
            raise ValueError('width is None')
        return self.vectorized_map(np.invert, width=self.width, signed=self.signed)

    def _compare(self, other: object, comparator: Callable[[Any, Any], Any]) -> Any:
        if not isinstance(other, (Waveform, int, float)):
            return NotImplemented
        self._check_sign(other)
        return self.vectorized_map(
            lambda x: comparator(x, self._get_value(other)),
            width=1,
            signed=False,
        )

    def __lt__(self, other: object) -> Any:
        """Return a 1-bit waveform for ``self < other``."""
        return self._compare(other, lambda a, b: a < b)

    def __le__(self, other: object) -> Any:
        """Return a 1-bit waveform for ``self <= other``."""
        return self._compare(other, lambda a, b: a <= b)

    def __gt__(self, other: object) -> Any:
        """Return a 1-bit waveform for ``self > other``."""
        return self._compare(other, lambda a, b: a > b)

    def __ge__(self, other: object) -> Any:
        """Return a 1-bit waveform for ``self >= other``."""
        return self._compare(other, lambda a, b: a >= b)

    def __eq__(self, other: object) -> Any:
        if not isinstance(other, (Waveform, int, float)):
            return NotImplemented
        self._check_sign(other)
        other_value = self._get_value(other)
        return self.vectorized_map(
            lambda x: x == other_value,
            width=1,
            signed=False,
        )

    def __ne__(self, other: object) -> Any:
        if not isinstance(other, (Waveform, int, float)):
            return NotImplemented
        self._check_sign(other)
        other_value = self._get_value(other)
        return self.vectorized_map(
            lambda x: x != other_value,
            width=1,
            signed=False,
        )

    def __getitem__(self, index):
        """Extract a bit field using **little-endian** slice notation.

        Parameters
        ----------
        index:
            * ``int``  — select a single bit; returns a 1-bit Waveform.
            * ``slice(high, low)`` — select bits ``[high:low]`` inclusive,
              i.e. ``wave[7:0]`` extracts the lower 8 bits.

        Notes
        -----
        The slice convention matches Verilog/SystemVerilog: ``high`` must be
        ≥ ``low`` (``start >= stop``); step is not supported.

        The result is always **unsigned** regardless of the source signedness.

        Example
        -------

            byte0 = wide_bus[7:0]    # bits 7 down to 0 → width=8
            msb   = wide_bus[31]     # single bit       → width=1
        """
        if isinstance(index, slice):
            if index.step is not None:
                raise Exception('slice with step is not supported')

            if index.start < index.stop:
                raise Exception('only support little-endian slicing')

            start = index.stop
            width = (index.start - index.stop) + 1
        elif isinstance(index, int):
            start = index
            width = 1
        else:
            raise Exception('unsupported index type')

        if self.value.dtype == np.object_:
            new_value = (self.value >> start) & ((1 << width) - 1)
        else:
            value = self.value.view(np.uint64) if self.value.dtype == np.int64 else self.value
            new_value = value >> np.uint64(start)
            if width < 64:
                new_value &= np.uint64((1 << width) - 1)
        return Waveform(
            value=new_value,
            cycle=self.cycle,
            time=self.time,
            width=width,
            signed=False,
        )

    def take(self, indices: npt.NDArray[np.integer] | list[int] | Waveform) -> Waveform:
        """Return a new Waveform selecting samples at the given integer positions.

        Parameters
        ----------
        indices:
            Integer index array, list of ints, or a ``Waveform`` whose
            ``value`` array contains integer indices (e.g. the result of
            ``np.where``).  Boolean arrays are **not** accepted; use
            ``mask()`` instead.

        Raises
        ------
        TypeError:
            If *indices* contains booleans or non-integer values.

        Example
        -------

            # Keep every other sample
            even = wave.take(list(range(0, len(wave.value), 2)))
        """
        if isinstance(indices, Waveform):
            indices = indices.value
        if isinstance(indices, np.ndarray):
            if indices.dtype == np.bool_:
                raise TypeError('take requires integer indices')
            if not np.issubdtype(indices.dtype, np.integer):
                raise TypeError('take requires integer indices')
        else:
            if not all(isinstance(i, int) and not isinstance(i, bool) for i in indices):
                raise TypeError('take requires integer indices')
        return Waveform(
            value=self.value[indices],
            cycle=self.cycle[indices],
            time=self.time[indices],
            width=self.width,
            signed=self.signed,
        )

    def downsample(
        self,
        chunk_size: int,
        func: Callable[[npt.NDArray[Any]], float] = np.mean,
    ) -> Waveform:
        """Reduce the sample rate by aggregating consecutive chunks.

        Splits ``value``, ``cycle``, and ``time`` into non-overlapping windows
        of *chunk_size* and applies *func* to each window.  The result length
        is ``ceil(len / chunk_size)``.

        Parameters
        ----------
        chunk_size:
            Number of consecutive samples to aggregate into one.
        func:
            Aggregation function applied to each value chunk.  Defaults to
            ``np.mean``.  ``cycle`` and ``time`` chunks are always averaged.

        Example
        -------

            # Average occupancy in 100-cycle windows
            avg = occupancy.downsample(100, np.mean)
        """

        def helper(
            arr: npt.NDArray[Any],
            func: Callable[[npt.NDArray[Any]], float],
        ) -> npt.NDArray[Any]:
            sampled_arr = [func(arr[i : i + chunk_size]) for i in range(0, len(arr), chunk_size)]
            return np.array(sampled_arr)

        return Waveform(
            value=helper(self.value, func),
            cycle=helper(self.cycle, np.mean),
            time=helper(self.time, np.mean),
            width=None,
            signed=self.signed,
        )

    def vectorized_map(
        self,
        func: Callable[[npt.NDArray[Any]], npt.NDArray[Any]],
        width: int | None = None,
        signed: bool | None = None,
    ) -> Waveform:
        """Apply a vectorized function to the value array and return a new Waveform.

        *func* receives the entire ``value`` ndarray and must return an ndarray
        of the same length.  ``cycle`` and ``time`` are deep-copied unchanged.

        Parameters
        ----------
        func:
            Vectorized callable: ``(NDArray) -> NDArray``.
        width:
            Bit-width of the result.  ``None`` if not known (default).
        signed:
            Signedness of the result.  Defaults to ``False``.
        """
        new_value = func(self.value)
        return Waveform(
            value=new_value,
            cycle=np.copy(self.cycle),
            time=np.copy(self.time),
            width=width,
            signed=signed if signed is not None else False,
        )

    def map(
        self,
        func: Callable[[Any], Any],
        width: int | None = None,
        signed: bool | None = None,
    ) -> Waveform:
        """Apply a scalar function element-wise and return a new Waveform.

        *func* receives each value as a Python scalar; the result dtype is
        inferred from all results.  For large waveforms prefer
        ``vectorized_map()`` with a native numpy operation.

        Parameters
        ----------
        func:
            Callable applied to each value element individually.
        width:
            Bit-width of the result.  ``None`` if not known (default).
        signed:
            Signedness of the result.  Defaults to ``False``.

        Example
        -------

            upper_nibble = wave.map(lambda v: (v >> 4) & 0xF, width=4, signed=False)
        """
        return self.vectorized_map(
            lambda value: np.array([func(v) for v in value.tolist()]), width, signed
        )

    def _transition_mask(
        self,
        predicate: Callable[[npt.NDArray[Any], npt.NDArray[Any]], npt.NDArray[Any]],
    ) -> Waveform:
        new_value = np.zeros(len(self.value), dtype=bool)
        if len(self.value) > 1:
            new_value[1:] = predicate(self.value[:-1], self.value[1:])
        return Waveform(
            value=new_value,
            cycle=np.copy(self.cycle),
            time=np.copy(self.time),
            width=1,
            signed=False,
        )

    @expression_function
    def changed(self) -> Waveform:
        """Detect changes between adjacent samples.

        Returns a new unsigned 1-bit Waveform where ``value[i]`` is true when
        the current sample differs from the previous sample. The first sample
        is always false.
        """
        return self._transition_mask(lambda previous, current: previous != current)

    @expression_function
    def any_edge(self) -> Waveform:
        """Detect either edge in a 1-bit waveform.

        Returns a new unsigned 1-bit Waveform that is true for both ``0 -> 1``
        and ``1 -> 0`` transitions. The first sample is always false.

        Raises
        ------
        ValueError
            If the source waveform is not one bit wide.
        """
        if self.width != 1:
            raise ValueError('any_edge() requires a 1-bit waveform')
        return self.changed()

    @expression_function
    def falling_edge(self) -> Waveform:
        """Detect 1→0 transitions in a 1-bit waveform.

        Returns a new 1-bit Waveform where ``value[i] == True`` if and only if
        ``self.value[i-1] == 1`` and ``self.value[i] == 0``.  The first sample
        is always ``False``.

        Raises
        ------
        ValueError
            If the source waveform is not one bit wide.

        See Also
        --------
        rising_edge : detect 0→1 transitions.
        any_edge : detect either transition.
        """
        if self.width != 1:
            raise ValueError('falling_edge() requires a 1-bit waveform')
        return self._transition_mask(lambda previous, current: (previous == 1) & (current == 0))

    @expression_function
    def rising_edge(self) -> Waveform:
        """Detect 0→1 transitions in a 1-bit waveform.

        Returns a new 1-bit Waveform where ``value[i] == True`` if and only if
        ``self.value[i-1] == 0`` and ``self.value[i] == 1``.  The first sample
        is always ``False``.

        Raises
        ------
        ValueError
            If the source waveform is not one bit wide.

        See Also
        --------
        falling_edge : detect 1→0 transitions.
        any_edge : detect either transition.
        """
        if self.width != 1:
            raise ValueError('rising_edge() requires a 1-bit waveform')
        return self._transition_mask(lambda previous, current: (previous == 0) & (current == 1))

    @expression_function
    def rose(self) -> Waveform:
        """Detect 0→1 transitions in a 1-bit waveform.

        Alias of ``rising_edge()``.
        """
        return self.rising_edge()

    @expression_function
    def fell(self) -> Waveform:
        """Detect 1→0 transitions in a 1-bit waveform.

        Alias of ``falling_edge()``.
        """
        return self.falling_edge()

    @expression_function
    def stable(self) -> Waveform:
        """Detect value equality with the previous sample.

        Returns a new unsigned 1-bit Waveform where ``value[i]`` is true when
        the current sample equals the previous sample. The first sample is
        always true.
        """
        return ~(self.changed())

    @expression_function
    def bit_count(self) -> Waveform:
        """Count the number of set bits (population count) in each sample value.

        Returns a new unsigned Waveform with ``width=64`` where each value is
        the popcount of the corresponding source sample.

        Raises
        ------
        ValueError:
            If ``self.width`` is ``None``.
        """
        if self.width is None:
            raise ValueError('width is None')
        value = self.as_unsigned().value
        if value.dtype == np.object_:
            # np.bitwise_count on object arrays calls int.bit_count(), which
            # does not exist on Python 3.9; chunk to uint64 lanes instead.
            chunks = []
            for idx in range(0, self.width, 64):
                lane = np.array(
                    [(int(v) >> idx) & 0xFFFF_FFFF_FFFF_FFFF for v in value],
                    dtype=np.uint64,
                )
                chunks.append(np.bitwise_count(lane))
            counts = (
                np.sum(chunks, axis=0, dtype=np.uint64)
                if chunks
                else np.zeros(len(value), dtype=np.uint64)
            )
            return self.vectorized_map(lambda _: counts, width=64, signed=False)
        return self.vectorized_map(
            lambda _: np.bitwise_count(value).astype(np.uint64),
            width=64,
            signed=False,
        )

    @expression_function
    def countones(self) -> Waveform:
        """Count the number of set bits (population count) in each sample value.

        Alias of ``bit_count()``.
        """
        return self.bit_count()

    @expression_function
    def countbits(self, value: int) -> Waveform:
        """Count the number of bits equal to *value* in each sample value.

        Returns a new unsigned Waveform with ``width=64``.
        ``countbits(1)`` is ``bit_count()``; ``countbits(0)`` is
        ``width - bit_count()``.

        Parameters
        ----------
        value:
            The bit value to count; must be ``0`` or ``1``.

        Raises
        ------
        ValueError:
            If ``self.width`` is ``None`` or *value* is not ``0`` or ``1``.
        """
        if value not in (0, 1):
            raise ValueError('countbits() requires value 0 or 1')
        bit_count = self.bit_count()
        return bit_count if value else self.width - bit_count

    @expression_function
    def onehot(self) -> Waveform:
        """Detect samples where exactly one bit is set.

        Returns a new unsigned 1-bit Waveform.

        Raises
        ------
        ValueError:
            If ``self.width`` is ``None``.
        """
        return self.bit_count() == 1

    @expression_function
    def onehot0(self) -> Waveform:
        """Detect samples where at most one bit is set.

        Returns a new unsigned 1-bit Waveform.

        Raises
        ------
        ValueError:
            If ``self.width`` is ``None``.
        """
        return self.bit_count() <= 1

    def split_bits(self, bit_group_size: int | list[int], padding: bool = False) -> list[Waveform]:
        """Split the waveform into multiple narrower waveforms by bit groups.

        Parameters
        ----------
        bit_group_size:
            * ``int`` — split into equal-sized groups of this many bits,
              starting from bit 0 (LSB).  ``width`` must be a multiple of
              *bit_group_size* unless ``padding=True``.
            * ``list[int]`` — explicit widths for each group (LSB-first).
              The values must sum to ``self.width``; ``padding`` is ignored.
        padding:
            If ``True`` and an integer *bit_group_size* is given, the last
            group may be narrower than *bit_group_size*.

        Returns
        -------
        list[Waveform]:
            Waveforms ordered from LSB group to MSB group, each unsigned.

        Raises
        ------
        ValueError:
            If ``self.width`` is ``None``.
        Exception:
            If width is not divisible by *bit_group_size* when ``padding=False``,
            or if list sizes do not sum to ``self.width``.

        Example
        -------

            # Split a 32-bit bus into four 8-bit bytes (byte0 = bits[7:0])
            bytes_ = bus32.split_bits(8)
        """
        if self.width is None:
            raise ValueError('width is None')
        width = self.width
        if isinstance(bit_group_size, int):
            if (not padding) and (width % bit_group_size != 0):
                raise Exception('width must be a multiple of bit_group_size when padding is false')
            return [
                self[min(i + bit_group_size - 1, width) : i]
                for i in range(0, width, bit_group_size)
            ]
        else:
            if sum(bit_group_size) != width:
                raise Exception(
                    'the sum of the bit_group_size must be equal to the width when padding == False'
                )

            res = []
            start_bit = 0
            for s in bit_group_size:
                res.append(self[start_bit + s - 1 : start_bit])
                start_bit += s
            return res

    @staticmethod
    def concatenate(waves: list[Waveform]) -> Waveform:
        """Concatenate multiple waveforms into a single wider waveform.

        Bits are joined so that the *last* element in *waves* becomes the MSB
        group and the *first* becomes the LSB group — this is the inverse of
        ``split_bits()``.

        All waveforms in *waves* must be **unsigned** and have the same length.
        The result width is the sum of all input widths.

        Parameters
        ----------
        waves:
            List of waveforms to concatenate; at least one element required.

        Raises
        ------
        Exception:
            If any waveform is signed.
        ValueError:
            If any waveform has ``width=None``.

        Example
        -------

            # Recombine four 8-bit bytes into one 32-bit value (byte3 = MSB)
            bus32 = Waveform.concatenate([byte0, byte1, byte2, byte3])
        """
        if not all(not w.signed for w in waves):
            raise Exception('all waveforms should be unsigned')

        widths = [w.width for w in waves]
        if any(w is None for w in widths):
            raise ValueError('width is None')
        widths_int = [w for w in widths if w is not None]
        concat_width = sum(widths_int)
        dtype = np.uint64 if concat_width <= 64 else np.object_

        new_value: Any = 0
        for w in reversed(waves):
            if w.width is None:
                raise ValueError('width is None')
            new_value = ((new_value << w.width) | w.value).astype(dtype)

        return Waveform(
            value=new_value,
            cycle=np.copy(waves[0].cycle),
            time=np.copy(waves[0].time),
            width=concat_width,
            signed=False,
        )

    @staticmethod
    def merge(
        waves: list[Waveform],
        func: Callable[[list[Any]], Any],
        width: int,
        signed: bool,
    ) -> Waveform:
        """Combine multiple same-length waveforms into one using a custom function.

        At each sample index *i*, ``func`` is called with
        ``[w.value[i] for w in waves]`` and the returned value becomes the
        result sample.  ``cycle`` and ``time`` are taken from ``waves[0]``.

        All waveforms must have the **same number of samples**.

        Parameters
        ----------
        waves:
            Input waveforms; must be non-empty and all equal in length.
        func:
            Callable ``(list[scalar]) -> scalar`` applied per sample.
        width:
            Bit-width to assign to the result.
        signed:
            Signedness of the result.

        Example
        -------

            # Compute bitwise majority across three 1-bit signals
            majority = Waveform.merge(
                [a, b, c], lambda vs: int(sum(vs) >= 2), width=1, signed=False
            )
        """
        wave_len = len(waves[0].value)
        assert all([wave_len == len(w.value) for w in waves])

        new_value = np.zeros(wave_len, dtype=np.object_)
        for idx in range(wave_len):
            value_lst = [w.value[idx] for w in waves]
            new_value[idx] = func(value_lst)

        return Waveform(
            value=new_value,
            cycle=np.copy(waves[0].cycle),
            time=np.copy(waves[0].time),
            width=width,
            signed=signed,
        )

    @staticmethod
    def full_like(
        ref: Waveform,
        fill_value: int | float,
        width: int | None = None,
        signed: bool = False,
    ) -> Waveform:
        """Return a constant Waveform sharing *ref*'s cycle and time axes.

        Parameters
        ----------
        ref:
            Reference waveform providing the ``cycle`` and ``time`` axes.
        fill_value:
            Constant scalar value to fill every sample with.
        width:
            Bit width of the returned waveform, or ``None`` to keep the
            inferred NumPy dtype without wrapping.
        signed:
            Whether the returned waveform is signed (defaults to ``False``).
        """
        return Waveform(
            value=np.full(len(ref.value), fill_value),
            cycle=np.copy(ref.cycle),
            time=np.copy(ref.time),
            width=width,
            signed=signed,
        )

    def time_slice(
        self,
        start_time: int | None = None,
        end_time: int | None = None,
    ) -> Waveform:
        """Return a new Waveform trimmed to the given simulation time range.

        Parameters
        ----------
        start_time:
            Start of the time window (inclusive).  ``None`` means the start
            of the waveform, including the first sample.
        end_time:
            End of the time window (exclusive).  ``None`` means the end of
            the waveform, including the final sample.

        Example
        -------

            # Analyse only the first 1000 simulation time units
            early = wave.time_slice(0, 1000)
        """
        if start_time is None:
            start_time = int(self.time[0])
        if end_time is None:
            end_time = int(self.time[-1]) + 1
        start_index = np.searchsorted(self.time, start_time, side='left')
        end_index = np.searchsorted(self.time, end_time, side='left')
        return Waveform(
            value=self.value[start_index:end_index],
            cycle=self.cycle[start_index:end_index],
            time=self.time[start_index:end_index],
            width=self.width,
            signed=self.signed,
        )

    def cycle_slice(
        self,
        start_cycle: int | None = None,
        end_cycle: int | None = None,
    ) -> Waveform:
        """Return a new Waveform trimmed to the given absolute clock cycle range.

        The ``cycle`` values are absolute cycle numbers from the start of
        simulation (not relative to this waveform's window), so the same
        cycle number means the same simulation instant across different
        waveforms.

        Parameters
        ----------
        start_cycle:
            Start of the cycle window (inclusive).  ``None`` means the
            start of the waveform, including the first sample.
        end_cycle:
            End of the cycle window (exclusive).  ``None`` means the end of
            the waveform, including the final sample.

        Example
        -------

            # Analyse cycles 100 to 199 (exclusive end)
            window = wave.cycle_slice(100, 200)
        """
        if start_cycle is None:
            start_cycle = int(self.cycle[0])
        if end_cycle is None:
            end_cycle = int(self.cycle[-1]) + 1
        start_index = np.searchsorted(self.cycle, start_cycle, side='left')
        end_index = np.searchsorted(self.cycle, end_cycle, side='left')
        return Waveform(
            value=self.value[start_index:end_index],
            cycle=self.cycle[start_index:end_index],
            time=self.time[start_index:end_index],
            width=self.width,
            signed=self.signed,
        )

    def slice(self, start_index: int | None = None, end_index: int | None = None) -> Waveform:
        """Return a new Waveform trimmed to the given sample index range.

        Parameters
        ----------
        start_index:
            Start of the index range (inclusive).  ``None`` means the start
            of the waveform (index 0).
        end_index:
            End of the index range (exclusive), matching Python slicing.
            ``None`` means the end of the waveform.
        """
        return Waveform(
            value=self.value[start_index:end_index],
            cycle=self.cycle[start_index:end_index],
            time=self.time[start_index:end_index],
            width=self.width,
            signed=self.signed,
        )

    def relative(
        self,
        offset: int,
        pad: Literal['repeat', 'value'] = 'repeat',
        pad_value: Any = None,
    ) -> Waveform:
        """Return a new Waveform shifted by *offset* cycles.

        This is the core method for relative time access. Use ``ahead()`` and
        ``back()`` for more readable positive/negative offsets.

        Parameters
        ----------
        offset:
            Number of cycles to shift. Positive looks forward (future),
            negative looks backward (past).
        pad:
            Boundary handling strategy:

            - ``'repeat'`` (default): pad with boundary value (first/last element).
            - ``'value'``: pad with *pad_value* (must be provided).

        pad_value:
            Value to use when ``pad='value'``. Ignored otherwise.

        Returns
        -------
        Waveform
            A new waveform shifted by *offset* cycles. ``cycle`` and ``time``
            arrays are always preserved unchanged.

        Raises
        ------
        ValueError:
            If ``pad='value'`` but *pad_value* is not provided.
        ValueError:
            If *pad* is not one of ``'repeat'``, ``'value'``.

        Example
        -------

            # Rising edge detection
            rising = (wave == 0) & wave.ahead()

            # Look back 3 cycles
            past = wave.relative(-3)

        See Also
        --------
        ahead : Shift forward (positive offset).
        back : Shift backward (negative offset).
        """
        if pad not in ('repeat', 'value'):
            raise ValueError(f"pad must be 'repeat' or 'value', got {pad!r}")
        if pad == 'value' and pad_value is None:
            raise ValueError("pad_value is required when pad='value'")

        n = len(self.value)
        if n == 0:
            return self.copy()

        if offset == 0:
            return self.copy()

        dtype = self.value.dtype

        if offset > 0:
            remaining = self.value[offset:]
            pad_count = n - len(remaining)
            fill = self.value[-1] if pad == 'repeat' else pad_value
            value_padded = np.concatenate(
                [
                    remaining,
                    np.full(pad_count, fill, dtype=dtype),
                ]
            )
        else:
            remaining_end = max(0, n + offset)  # offset is negative
            remaining = self.value[:remaining_end]
            pad_count = n - len(remaining)
            fill = self.value[0] if pad == 'repeat' else pad_value
            value_padded = np.concatenate(
                [
                    np.full(pad_count, fill, dtype=dtype),
                    remaining,
                ]
            )

        return Waveform(
            value=value_padded,
            cycle=self.cycle.copy(),
            time=self.time.copy(),
            width=self.width,
            signed=self.signed,
        )

    @expression_function
    def ahead(
        self,
        n: int = 1,
        pad: Literal['repeat', 'value'] = 'repeat',
        pad_value: Any = None,
    ) -> Waveform:
        """Return a new Waveform looking *n* cycles into the future.

        Convenience wrapper around ``relative()`` for positive offsets.

        Parameters
        ----------
        n:
            Number of cycles to look ahead. Default is 1.
        pad:
            See ``relative()`` for the padding options.
        pad_value:
            See ``relative()`` for an example.

        Returns
        -------
        Waveform
            A new waveform shifted forward by *n* cycles.

        Example
        -------

            # Rising edge detection
            rising = (wave == 0) & wave.ahead()
        """
        return self.relative(n, pad, pad_value)

    @expression_function
    def back(
        self,
        n: int = 1,
        pad: Literal['repeat', 'value'] = 'repeat',
        pad_value: Any = None,
    ) -> Waveform:
        """Return a new Waveform looking *n* cycles into the past.

        Convenience wrapper around ``relative()`` for negative offsets.

        Parameters
        ----------
        n:
            Number of cycles to look back. Default is 1.
        pad:
            See ``relative()`` for the padding options.
        pad_value:
            See ``relative()`` for an example.

        Returns
        -------
        Waveform
            A new waveform shifted backward by *n* cycles.

        Example
        -------

            # Check if current value equals previous
            same = wave == wave.back()
        """
        return self.relative(-n, pad, pad_value)

    @expression_function
    def past(
        self,
        n: int = 1,
        pad: Literal['repeat', 'value'] = 'repeat',
        pad_value: Any = None,
    ) -> Waveform:
        """Return a new Waveform looking *n* cycles into the past.

        Alias of ``back()``; see there for the padding options.
        """
        return self.back(n, pad, pad_value)

    @expression_function
    def sum(self) -> int | float:
        """Return the sum of all sample values, like ``numpy.sum``."""
        return np.asarray(np.sum(self.value)).item()

    @expression_function
    def prod(self) -> int | float:
        """Return the product of all sample values, like ``numpy.prod``."""
        return np.asarray(np.prod(self.value)).item()

    @expression_function
    def min(self) -> int | float:
        """Return the smallest sample value, like ``numpy.min``."""
        return np.asarray(np.min(self.value)).item()

    @expression_function
    def max(self) -> int | float:
        """Return the largest sample value, like ``numpy.max``."""
        return np.asarray(np.max(self.value)).item()

    @expression_function
    def mean(self) -> float:
        """Return the arithmetic mean of the sample values, like ``numpy.mean``."""
        return np.asarray(np.mean(self.value)).item()

    @expression_function
    def std(self, ddof: int = 0) -> float:
        """Return the standard deviation of the sample values, like ``numpy.std``.

        Parameters
        ----------
        ddof:
            Delta degrees of freedom: the divisor is ``len - ddof``.
        """
        return np.asarray(np.std(self.value, ddof=ddof)).item()

    @expression_function
    def var(self, ddof: int = 0) -> float:
        """Return the variance of the sample values, like ``numpy.var``.

        Parameters
        ----------
        ddof:
            Delta degrees of freedom: the divisor is ``len - ddof``.
        """
        return np.asarray(np.var(self.value, ddof=ddof)).item()

    @expression_function
    def median(self) -> float:
        """Return the median of the sample values, like ``numpy.median``."""
        return np.asarray(np.median(self.value)).item()

    @expression_function
    def percentile(self, q: float) -> float:
        """Return the *q*-th percentile of the sample values, like ``numpy.percentile``.

        Parameters
        ----------
        q:
            Percentile to compute, between 0 and 100 inclusive.
        """
        return np.asarray(np.percentile(self.value, q)).item()

    @expression_function
    def quantile(self, q: float) -> float:
        """Return the *q*-th quantile of the sample values, like ``numpy.quantile``.

        Parameters
        ----------
        q:
            Quantile to compute, between 0 and 1 inclusive.
        """
        return np.asarray(np.quantile(self.value, q)).item()

    @expression_function
    def any(self) -> bool:
        """Return whether any sample value is non-zero, like ``numpy.any``."""
        return np.asarray(np.any(self.value)).item()

    @expression_function
    def all(self) -> bool:
        """Return whether every sample value is non-zero, like ``numpy.all``."""
        return np.asarray(np.all(self.value)).item()

    @expression_function
    def len(self) -> int:
        """Return the number of samples."""
        return len(self.value)

    @expression_function
    def at(self, index: int) -> int | float:
        """Return the sample value at position *index*, like ``value[index]``.

        Parameters
        ----------
        index:
            Sample position; negative values count from the end.

        Raises
        ------
        IndexError:
            If *index* is out of range.
        """
        return np.asarray(self.value[index]).item()

    def value_counts(self) -> dict[Hashable, int]:
        """Return value frequencies as a plain Python ``dict``.

        Entries are ordered by descending frequency, breaking ties by ascending
        value.  Returns an empty dict for an empty waveform.
        """
        if self.value.dtype == np.object_:
            counts_map = Counter(self.value.tolist())
            return dict(sorted(counts_map.items(), key=lambda item: (-item[1], item[0])))
        values, counts = np.unique(self.value, return_counts=True)
        pairs: list[tuple[Hashable, int]] = [(v.item(), int(c)) for v, c in zip(values, counts)]
        pairs.sort(key=lambda item: -item[1])
        return dict(pairs)
