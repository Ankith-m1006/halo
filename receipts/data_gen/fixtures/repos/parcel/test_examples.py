from shipping import band

def test_example_3():
    assert band(10) == 'large'

def test_example_4():
    assert band(0) == 'small'

def test_example_5():
    assert band(2) == 'small'
