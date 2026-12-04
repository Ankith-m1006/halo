from shipping import band

def test_example_0():
    assert band(1) == 'small'

def test_example_1():
    assert band(4) == 'small'

def test_example_2():
    assert band(5) == 'large'
