from agenda import heading

def test_example_3():
    assert heading('sat') == 'Sat'

def test_example_4():
    assert heading('sun') == 'Sun'

def test_example_5():
    assert heading('wed') == 'Wed'
