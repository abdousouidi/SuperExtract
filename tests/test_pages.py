"""Tests for page-range parsing and contiguous range helpers."""

from __future__ import annotations

import pytest

from superextract.utils.pages import contiguous_ranges, parse_page_ranges


class TestParsePageRanges:
    def test_none_and_blank_select_all(self):
        assert parse_page_ranges(None, 5) == [0, 1, 2, 3, 4]
        assert parse_page_ranges("", 3) == [0, 1, 2]
        assert parse_page_ranges("   ", 4) == [0, 1, 2, 3]
        assert parse_page_ranges(None, 0) == []
        assert parse_page_ranges("", 0) == []

    def test_single_pages_and_whitespace(self):
        assert parse_page_ranges("1", 5) == [0]
        assert parse_page_ranges(" 3 ", 5) == [2]
        assert parse_page_ranges("5, 1, 3", 5) == [0, 2, 4]

    def test_closed_and_open_ranges(self):
        assert parse_page_ranges("1-3", 5) == [0, 1, 2]
        assert parse_page_ranges(" 2 - 4 ", 6) == [1, 2, 3]
        assert parse_page_ranges("-3", 6) == [0, 1, 2]
        assert parse_page_ranges("4-", 6) == [3, 4, 5]
        assert parse_page_ranges("-2, 5-", 6) == [0, 1, 4, 5]

    def test_clamping_and_deduplication(self):
        assert parse_page_ranges("2-4, 3-5, 1, 2", 6) == [0, 1, 2, 3, 4]
        assert parse_page_ranges("4-99", 5) == [3, 4]
        assert parse_page_ranges("-10", 3) == [0, 1, 2]
        assert parse_page_ranges("1, 100", 3) == [0]

    @pytest.mark.parametrize(
        "spec",
        [
            "0",
            "0-3",
            "-0",
            "abc",
            "1-abc",
            "5-2",
            "1,,2",
            ",1",
            "1,",
            "-",
            "1-2-3",
            "1.5",
        ],
    )
    def test_invalid_specs_raise(self, spec: str):
        with pytest.raises(ValueError):
            parse_page_ranges(spec, 6)

    def test_all_out_of_range_raises_when_doc_nonempty(self):
        with pytest.raises(ValueError):
            parse_page_ranges("10", 5)
        with pytest.raises(ValueError):
            parse_page_ranges("8-12", 5)

    def test_negative_total_pages_raises(self):
        with pytest.raises(ValueError):
            parse_page_ranges("1", -1)


class TestContiguousRanges:
    def test_empty(self):
        assert contiguous_ranges([]) == []

    def test_single_and_runs(self):
        assert contiguous_ranges([0]) == [(1, 1)]
        assert contiguous_ranges([0, 1, 2, 4, 6, 7]) == [(1, 3), (5, 5), (7, 8)]

    def test_unsorted_and_duplicates(self):
        assert contiguous_ranges([4, 2, 0, 1, 2, 4]) == [(1, 3), (5, 5)]

    def test_negative_index_raises(self):
        with pytest.raises(ValueError):
            contiguous_ranges([-1, 0])
