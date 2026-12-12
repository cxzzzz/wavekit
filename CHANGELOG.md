# Changelog

All notable changes to this project are documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.0.0/),
and this project follows [Semantic Versioning](https://semver.org/).

## Unreleased

## v0.8.5 - 2026-12-13

### Added

- `Waveform.value_counts()` returns value frequencies as a plain Python `dict`
  ordered by descending count.
- `Waveform.full_like(ref, fill_value, width=None, signed=False)` builds a
  constant waveform sharing `ref`'s cycle and time axes.

### Changed

- Bundle the English Markdown documentation under `wavekit/docs/` in wheels.

## v0.8.4 - 2026-12-12

### Added

- `Waveform` aggregation methods that return plain Python scalars: `sum`,
  `prod`, `min`, `max`, `mean`, `std`, `var`, `median`, `percentile`,
  `quantile`, `any`, `all` (same semantics as NumPy), plus `len` and `at`.
  They are also available in expressions, e.g. `mean(x)`.
- `wavekit.open(path)` opens a waveform with the reader for its extension
  (`.vcd`, `.fst`, or `.fsdb`).

### Changed

- Cache decoded clock edges per reader (including aliased clocks in VCD/FST)
  and speed up VCD/FST value decoding, significantly accelerating repeated
  `load_waveform` / `load_unknown_mask` calls on the same clock.

### Fixed

- Opening a missing file now raises `FileNotFoundError`. `VcdReader` and
  `FstReader` used to abort with an uncatchable backend panic, and `FsdbReader`
  reported it as a runtime setup failure.
- Integer waveforms with a width wrap their values into it, like a register:
  4-bit unsigned `1 - 3` is `14` instead of `18446744073709551614`.
  `as_signed()` and `as_unsigned()` on 64-bit waveforms no longer raise
  `OverflowError`.
- Signed waveforms: `|`, `^`, `&`, and `~` return signed results, and `~`, bit
  selection, and `bit_count()` work (they returned unsigned values, raised
  `TypeError`, or counted the bits of the absolute value).
- `8 >> x`, `8 << x`, and `2 ** x` with the scalar on the left compute in the
  right direction (they computed `x >> 8` and `x << 8`, or raised `TypeError`),
  and `x >> y` no longer requires both waveforms to have the same width.
- `map()` infers the result dtype from all results instead of the first one
  (`[1, 0.5]` became `[1, 0]`, and a later result wider than 64 bits raised
  `OverflowError`).
- `MatchRecords` start and end cycle and time are `uint64`, like reader output
  (they were `int64`).

## v0.8.3 - 2026-10-29

### Added

- `clock_domain(reset=..., reset_active_level='high'|'low')` and the matching
  `load_waveform` / `load_unknown_mask` parameters drop the samples taken while
  reset is active. `load_matched_waveforms`, `load_matched_unknown_masks`
  (`reset_path=`) and `eval` (`reset=`) pair a reset query with the matched
  signals the same way as the clock.

## v0.8.2 - 2026-10-15

### Fixed

- `load_waveform(signed=True)` and the other `signed=` loaders now apply the
  two's-complement conversion, so values match `.as_signed()` instead of
  keeping the raw unsigned bit pattern (#26).

## v0.8.1 - 2026-09-18

### Changed

- Build the Pyodide wheel for CPython 3.14 instead of CPython 3.13.

## v0.8.0 - 2026-09-18

### Changed (breaking)

- Rename `Waveform.clock` to `Waveform.cycle` for the absolute clock-cycle
  axis; a read-only deprecated `Waveform.clock` property still returns
  `cycle`. The `Waveform.data` recarray field `clock` is renamed to `cycle`
  accordingly, and the `Waveform(clock=...)` constructor keyword becomes
  `cycle=` (positional calls are unaffected).
- Rename reader window parameters `begin_time` / `begin_cycle` to
  `start_time` / `start_cycle` in `load_waveform`, `load_unknown_mask`,
  `load_matched_waveforms`, `load_matched_unknown_masks`, and `eval`
  (`end_time` / `end_cycle` are unchanged).
- Rename reader metadata property `begin_time` to `start_time`
  (inclusive, matching `end_time`).
- Rename `Waveform.slice` parameters `begin_idx` / `end_idx` to
  `start_index` / `end_index`, and `time_slice` / `cycle_slice` parameters
  `begin_time` / `end_time` / `begin_cycle` / `end_cycle` to
  `start_time` / `end_time` / `start_cycle` / `end_cycle`.
- Remove the `include_end` parameter from `Waveform.slice`,
  `time_slice`, and `cycle_slice`. All selection windows are now
  uniformly half-open `[start, end)`; replace `include_end=True` with
  an end bound of `last + 1` (e.g. `cycle_slice(10, 20 + 1)`).
- Replace the `vcdvcd` / `pylibfst` backends of `VcdReader` and `FstReader`
  with a shared wellen-based implementation backed by the new
  `wavekit-pywellen` dependency;
  loaded values and window semantics are unchanged.
- VCD/FST hierarchy now follows the FSDB composite model: arrays appear as
  ARRAY parent nodes instead of flat leaves, and FST structs/unions become
  composite `Signal` nodes instead of `Scope` nodes.

### Added

- Add SystemVerilog-style waveform helpers: `past()`, `rose()`, `fell()`,
  `stable()`, `countones()`, `countbits()`, `onehot()`, and `onehot0()`.
- Add clock domains: `with r.clock_domain(clock='tb.clk')` makes
  `Signal.w` / `Signal.m` / `Signal.waveform()` / `Signal.unknown_mask()`
  load against an ambient sampling recipe. `clock` / `clock_path` on
  `load_waveform`, `load_unknown_mask`, `load_matched_waveforms`, and
  `load_matched_unknown_masks` now default to `None` and fall back to the
  same ambient domain when omitted; an explicit `clock` always takes every
  sampling parameter from that call, ignoring any active domain.
- Add dict-style hierarchy access: `reader[path]` returns the `Signal` or
  `Scope` at an exact path, nested lookups (`scope["a.b"]`) resolve relative
  paths, and `sig[7:4]` bit-selects like `Waveform` indexing.
- Add `Reader.get_matched_nodes()`, a kind-agnostic `get_matched_signals()` /
  `get_matched_scopes()` counterpart.
- Allow omitting `Waveform.slice()` bounds: `start_index` and `end_index`
  default to `None`, following Python slicing semantics
  (`wave.slice(2)`, `wave.slice(end_index=5)`).
- Add Linux, macOS arm64, and Pyodide/PyEmscripten wheel builds.

## v0.7.3 - 2026-08-28

### Changed
- Remove the redundant `CaptureKey` type alias from the public API.
  Matched-query results remain keyed by tuples of `Capture` objects.

### Added
- Add exact-path `Reader.get_signal()` and `Reader.get_scope()` hierarchy lookups.
- Allow declarative `Pattern.consume()` to create a private channel when
  `channel` is omitted.
- Add `Waveform.changed()` for value changes and `Waveform.any_edge()` for
  either edge of a one-bit waveform.

## v0.7.2 - 2026-08-25

### Added
- Extend `Reader.eval()` to support richer waveform expressions, including
  function calls, nested calls, and complete matcher-path expressions such as
  `rising_edge(falling_edge(tb.dut.**./valid/))`.
- Add relational Waveform operators `<`, `<=`, `>`, and `>=`.

## v0.7.1 - 2026-08-23

### Changed
- Improve repeated recursive query-path matching performance for `**` and `$$`
  by caching reusable hierarchy candidates.
- Refactor recursive capture restoration and matcher range-selection handling
  while keeping ordinary query-path behavior unchanged.
- Suppress the NPI startup banner by default when reading FSDB files.
  Pass `FsdbReader(..., quiet=False)` to re-enable it.
- Remove the pynpi bootstrap; FSDB runtime initialization now calls
  `npi_init` directly through the Cython reader.

## v0.7.0 - 2026-07-26

### Breaking Changes
- Redesign Pattern imports and execution. Pattern APIs now live under
  `wavekit.pattern`, and execution uses module-level `match(...)` /
  `collect(...)` instead of `Pattern().match()` / `Pattern().timeout(...)`.

- Replace `MatchResult` with `MatchRecords` / `MatchRecord`. Results now support
  row access with `records[i]`, slicing, structured start/end points, status
  objects, and capture columns.

- Replace enum-style Pattern statuses and `valid` helpers. Use
  `MatchStatus.OK()`, `MatchStatus.Timeout(message)`,
  `MatchStatus.RequireViolated(message)`, plus `ok`, `failed`,
  `filter_ok()`, `filter_failed()`, and `filter_status(...)`.

- Update Pattern timing and blocking semantics. `wait(...)` observes events,
  `consume(...)` claims events exclusively for channel-based pairing, and
  successful blocking steps continue in the same cycle. Use `delay(1)` for
  next-cycle behavior.

- Rename matched-reader parameters from `pattern` / `clock_pattern` to
  `signal_path` / `clock_path`.

- Change matched-reader keys from plain captured values to typed `CaptureKey`
  tuples containing capture objects such as `BraceCapture` and `RegexCapture`.

- Replace legacy `wavekit.scope`, `wavekit.signal`, and
  `wavekit.readers.pattern_parser` modules with the unified hierarchy/query
  model under `wavekit.readers`.

### Added
- Add programmable Pattern execution with normal Python functions through
  `match(body)` for checks and `collect(body)` for extraction.

- Add Pattern failure diagnostics with `require_message=` and
  `timeout_message=`.

- Add experimental unknown-mask loading APIs:
  `load_unknown_mask(...)` and `load_matched_unknown_masks(...)`.

- Add unified query matcher support for canonical `/regex/` syntax, `*` / `**`
  wildcards, and typed capture objects.

### Changed
- Unify reader hierarchy, signal resolution, query matching, and matched loading
  across VCD, FST, and FSDB readers.

- Improve range handling for native ranges, non-zero ranges, scalar bit selects,
  packed ranges, and FSDB leaf signals.

- Improve `Waveform.__repr__` / `__str__`.

- Make `Waveform.compress()` preserve value-change points and the final sample.

### Fixed
- Fix Pattern zero-time declarative loops so they cannot run forever in the same
  cycle.

- Avoid double-evaluating the first unguarded declarative `wait(...)` trigger.

- Improve VCD/FST/FSDB reader behavior for empty signals, invalid ranges,
  composite signals, and X/Z handling.

- Validate `xz_value` consistently.

## v0.6.1 - 2026-05-23

### Fixed
- Fix wheel packaging for Cython reader extensions so installed wheels expose `wavekit.readers.value_change` and FSDB extension modules at their runtime import paths.

## v0.6.0 - 2026-05-23

### Added
- Add `FstReader` for loading FST waveform files through the same reader APIs as VCD and FSDB.
- Add `Channel`-based FIFO consumption to Pattern matching for ordered request/response pairing and per-ID routing.
- Add relative time access helpers for waveform analysis.
- Add Chinese README documentation.

### Changed
- Refactor the pattern API around tick, channel, capture mode, and require semantics.
- Improve VCD reader error reporting for empty value-change data and unsupported sub-range access.

### Fixed
- Fix FSDB array signal value parsing and reader resource handling.
- Restrict pattern trigger optimization to `wait()` steps.
