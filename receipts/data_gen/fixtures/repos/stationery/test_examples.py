from stock import available

def test_example_3():
    assert available(9, 4) == 5

def test_example_4():
    assert available(12, 1) == 11

def test_example_5():
    assert available(7, 2) == 5
