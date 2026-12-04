from agenda import heading

def test_example_0():
    assert heading('monday') == 'Monday'

def test_example_1():
    assert heading('TUESDAY') == 'Tuesday'

def test_example_2():
    assert heading('friday') == 'Friday'
