from reading import remaining

def test_example_3():
    assert remaining(6, 0) == 6

def test_example_4():
    assert remaining(1, 0) == 1

def test_example_5():
    assert remaining(12, 7) == 5
