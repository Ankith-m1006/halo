from stock import available

def test_example_0():
    assert available(10, 3) == 7

def test_example_1():
    assert available(2, 2) == 0

def test_example_2():
    assert available(6, 0) == 6
