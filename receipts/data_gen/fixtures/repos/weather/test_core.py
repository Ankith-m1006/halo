from forecast import fahrenheit

def test_example_0():
    assert fahrenheit(0) == 32

def test_example_1():
    assert fahrenheit(10) == 50

def test_example_2():
    assert fahrenheit(20) == 68
