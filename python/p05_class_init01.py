#def father(name):

class Father:
    def __init__(self, name):
        self.name = name
        print("Father __init__ 실행됨.")
        print(self.name, "아빠")

aaa = Father("창훈")
# Father __init__ 실행됨.
# 창훈 아빠
print("=========================================")
class Son(Father):
    def __init__(self, name):
        print("Son __init__ 시작.")
        super().__init__(name)
        print("Son __init__ 종료.")

bbb = Son("재민")
# Son __init__ 시작.
# Father __init__ 실행됨.
# 재민 아빠
# Son __init__ 종료.