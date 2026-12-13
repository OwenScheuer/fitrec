import gzip
from concurrent.futures import ThreadPoolExecutor

import pytest

from fitrec.parsing import RecordParseError, bounded_map, iter_line_chunks, parse_record


def test_parses_python_dict_literal_not_json():
    record = parse_record("{'a': None, 'b': [1, 2.5], 'c': 'x'}\n")
    assert record == {"a": None, "b": [1, 2.5], "c": "x"}


@pytest.mark.parametrize("line", ["__import__('os').system('true')", "{'a': open('x')}", "{broken", "nan", ""])
def test_rejects_code_and_malformed_lines(line):
    with pytest.raises(RecordParseError):
        parse_record(line)


def test_rejects_non_dict_literal():
    with pytest.raises(RecordParseError, match="expected dict"):
        parse_record("[1, 2, 3]")


def test_chunks_carry_line_numbers_and_all_lines(tmp_path):
    path = tmp_path / "x.gz"
    with gzip.open(path, "wt") as handle:
        handle.writelines(f"{i}\n" for i in range(7))
    chunks = list(iter_line_chunks(path, 3))
    assert [(c[0], c[1], len(c[2])) for c in chunks] == [(0, 0, 3), (1, 3, 3), (2, 6, 1)]


def test_truncated_gzip_raises_rather_than_returning_partial_data(tmp_path):
    path = tmp_path / "x.gz"
    with gzip.open(path, "wt") as handle:
        handle.writelines(f"{{'i': {i}}}\n" for i in range(50_000))
    path.write_bytes(path.read_bytes()[:-1000])
    with pytest.raises((EOFError, gzip.BadGzipFile)):
        list(iter_line_chunks(path, 100))


def test_bounded_map_keeps_order_and_limits_pending():
    consumed = []

    def source():
        for i in range(20):
            consumed.append(i)
            yield (i,)

    with ThreadPoolExecutor(2) as pool:
        results = bounded_map(pool, lambda x: x * 2, source(), max_pending=3)
        assert next(results) == 0
        assert len(consumed) <= 4  # input isn't drained ahead of the consumer
        assert list(results) == [i * 2 for i in range(1, 20)]


def test_bounded_map_serial():
    assert list(bounded_map(None, lambda x: x + 1, [(1,), (2,)], 1)) == [2, 3]
