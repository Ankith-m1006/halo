from loans import due

def test_example_3():
    assert due(2, 0) == 2

def test_example_4():
    assert due(9, 1) == 10

def test_example_5():
    assert due(7, 8) == 15
