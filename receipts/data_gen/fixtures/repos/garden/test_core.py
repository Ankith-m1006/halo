from watering import litres

def test_example_0():
    assert litres(2, True) == 4

def test_example_1():
    assert litres(3, False) == 3

def test_example_2():
    assert litres(1, False) == 1
