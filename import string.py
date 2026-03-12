import string
n=input()
m=[]
for i in n:
    if(i.isalpha()):
        m.append(i)
m.reverse()
for i in range(0,len(n)):
    if(n[i] in string.punctuation):
        m.insert(i,n[i])
print(''.join(m))