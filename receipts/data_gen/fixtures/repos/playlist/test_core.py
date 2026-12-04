from tracks import duration

def test_example_0():
    assert duration([1, 4]) == 5

def test_example_1():
    assert duration([30]) == 30

def test_example_2():
    assert duration([]) == 0
