from forecast import fahrenheit

def test_example_3():
    assert fahrenheit(-10) == 14

def test_example_4():
    assert fahrenheit(100) == 212

def test_example_5():
    assert fahrenheit(5) == 41
