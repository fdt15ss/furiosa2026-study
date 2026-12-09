#def father(name):

class Father:
    def __init__(self, name):
        self.name = name
        print("Father __init__ 실행됨.")
        print(self.name, "아빠")

aaa = Father("창훈")