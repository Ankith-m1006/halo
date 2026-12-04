from loans import due

def test_example_0():
    assert due(1, 7) == 8

def test_example_1():
    assert due(10, 3) == 13

def test_example_2():
    assert due(0, 5) == 5
