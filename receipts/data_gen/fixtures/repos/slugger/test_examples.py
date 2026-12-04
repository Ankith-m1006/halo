from slugs import slug

def test_example_3():
    assert slug('News') == 'news'

def test_example_4():
    assert slug('X Y') == 'x-y'

def test_example_5():
    assert slug('one') == 'one'
