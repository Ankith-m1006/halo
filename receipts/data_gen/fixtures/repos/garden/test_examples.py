from watering import litres

def test_example_3():
    assert litres(5, True) == 10

def test_example_4():
    assert litres(8, False) == 8

def test_example_5():
    assert litres(0, True) == 0
