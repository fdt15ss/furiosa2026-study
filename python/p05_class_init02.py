# 05-1 카피

#def father(name):

class Father:
    def __init__(self, name):
        self.name = name
        print("Father __init__ 실행됨.")
        print(self.name, "아빠")
    babo = 4

aaa = Father("창훈")
# Father __init__ 실행됨.
# 창훈 아빠
print("=========================================")
class Son(Father):
    def __init__(self, name):
        print("Son __init__ 시작.")
        super().__init__(name)
        print("Son __init__ 종료.")
        print("바보 + 천재 =", super().babo + self.cheonje)
        print("바보 + 천재 =", self.babo + self.cheonje)
    cheonje = 5
    print(Father.babo + cheonje)
    

bbb = Son("재민")
# Son __init__ 시작.
# Father __init__ 실행됨.
# 재민 아빠
# Son __init__ 종료.

####### 맹그러봐 #######
# 바보 + 천재 = 9

print(bbb.cheonje)
print(Son.cheonje)
print(aaa.babo)
print(Father.babo)
print(bbb.babo)
print(Son.babo)
