from portions import scale

def test_example_3():
    assert scale(2, 8) == 4

def test_example_4():
    assert scale(0, 4) == 0

def test_example_5():
    assert scale(10, 2) == 5
