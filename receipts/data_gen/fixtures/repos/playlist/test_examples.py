from tracks import duration

def test_example_3():
    assert duration([0, 10]) == 10

def test_example_4():
    assert duration([100, 20]) == 120

def test_example_5():
    assert duration([7, 8]) == 15
