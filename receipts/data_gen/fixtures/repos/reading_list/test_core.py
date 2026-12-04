from reading import remaining

def test_example_0():
    assert remaining(10, 2) == 8

def test_example_1():
    assert remaining(5, 5) == 0

def test_example_2():
    assert remaining(8, 3) == 5
