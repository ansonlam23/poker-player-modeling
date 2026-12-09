import numpy as np

from pokermodel.history import HistoryBook


def test_book_releases_in_end_order():
    book = HistoryBook(2)
    book.hold(100, "a", np.array([1, 0], dtype=np.uint8))
    book.hold(50, "a", np.array([0, 1], dtype=np.uint8))
    book.release_until(49)
    assert list(book.get("a")) == [0, 0]
    book.release_until(50)
    assert list(book.get("a")) == [0, 1]
    book.release_until(1000)
    assert list(book.get("a")) == [1, 1]
    assert list(book.get("nobody")) == [0, 0]


def test_book_totals_do_not_overflow_uint8():
    book = HistoryBook(1)
    for t in range(300):
        book.hold(t, "a", np.array([1], dtype=np.uint8))
    book.release_until(1000)
    assert book.get("a")[0] == 300
