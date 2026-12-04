from billing import subtotal

def test_example_0():
    assert subtotal([3, 4]) == 9

def test_example_1():
    assert subtotal([10]) == 12

def test_example_2():
    assert subtotal([0]) == 2
