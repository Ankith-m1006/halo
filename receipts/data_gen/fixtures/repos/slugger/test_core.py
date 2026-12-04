from slugs import slug

def test_example_0():
    assert slug('Hello World') == 'hello-world'

def test_example_1():
    assert slug('ABC') == 'abc'

def test_example_2():
    assert slug('a b c') == 'a-b-c'
