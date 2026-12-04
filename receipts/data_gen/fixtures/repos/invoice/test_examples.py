from billing import subtotal

def test_example_3():
    assert subtotal([1, 2, 3]) == 8

def test_example_4():
    assert subtotal([8, 9]) == 19

def test_example_5():
    assert subtotal([2]) == 4
