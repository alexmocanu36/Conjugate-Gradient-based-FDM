# -*- coding: utf-8 -*-
"""
Created on Tue Feb 17 13:08:29 2026

@author: alexandru
"""

import numpy as np
import math as mt
import matplotlib.pyplot as plt
from mpl_toolkits import mplot3d

def SDM(A,b,x_0,itmax,TOL):
    
    x_k=x_0
    r_k=b-A@x_0
    k=0
    while np.linalg.norm(r_k)>=TOL and k<itmax:
        k=k+1
        l_k=(r_k@r_k)/(r_k@A@r_k)
        x_k=x_k+l_k*r_k
        r_k=r_k-l_k*A@r_k
    k_f=k
    return x_k,k_f


def CGM(A,b,x_0,itmax,TOL):
    
    
    k=0
    x=x_0
    r=b-A@x
    ro_new=r@r
    ro_old=1
    while mt.sqrt(ro_new>TOL*np.linalg.norm(b)) and k<itmax:
        k=k+1
        if k==1:
            p=r
        else: 
            beta=ro_new/ro_old
            p=r+beta*p
        w=A@p
        l=ro_new/(p@w)
        x=x+l*p
        r=r-l*w
        ro_old=ro_new
        ro_new=r@r
    k_f=k
    return (x)



def PCGM(A,b,P,x_0,itmax,TOL):
    
    k=0
    
    x_k=x_0
    r_k=b-A@x_k
    z_k=np.linalg.inv(P)@r_k
    
    z_l=z_k
    r_l=r_k
    while np.linalg.norm(b-A@x_k)>=TOL and k<itmax:
        k=k+1
       
        if k==1:
            p_k=z_k
        else:
            beta_k=np.dot(z_k,r_k)/np.dot(z_l,r_l)
            p_k=z_k+beta_k*p_k
            
        if k>=2:
            z_l=z_k
            r_l=r_k
             
        
        l_k=np.dot(z_k,r_k)/np.dot((A@p_k),p_k)
        x_k=x_k+l_k*p_k
        
        r_k=r_k-l_k*(A@p_k)
        z_k=np.linalg.inv(P)@r_k
    k_f=k
    return (x_k)


def CGNR(A,b,x_0,itmax,TOL):
    k=0
    x_k=x_0
    r_k=b-A@x_0
    r_l=r_k
    while np.linalg.norm(b-A@x_k)>=TOL and k<itmax:
        k+=1
        if k==1:
            p_k=np.transpose(A)@r_k
        else:
            beta_k=np.dot(np.transpose(A)@r_k,np.transpose(A)@r_k)/np.dot(np.transpose(A)@r_l,np.transpose(A)@r_l)
            p_k=np.transpose(A)@r_k+beta_k*p_k
        if k>=2:
            r_l=r_k
        alpha_k=np.dot(np.transpose(A)@r_k,np.transpose(A)@r_k)/np.dot(np.transpose(A)@p_k,np.transpose(A)@p_k)
        x_k=x_k+alpha_k*p_k
        r_k=r_k-alpha_k*A@p_k
    k_f=k
        
    return (x_k,k_f)

def CGNE(A,b,x_0,itmax,TOL):
    
    A=A@np.transpose(A)
    k=0
    x=x_0
    r=b-A@x
    ro_new=r@r
    ro_old=1
    while mt.sqrt(ro_new>TOL*np.linalg.norm(b)) and k<itmax:
        k=k+1
        if k==1:
            p=r
        else: 
            beta=ro_new/ro_old
            p=r+beta*p
        w=A@p
        l=ro_new/(p@w)
        x=x+l*p
        r=r-l*w
        ro_old=ro_new
        ro_new=r@r
    x=np.transpose(A)@x
    k_f=k
    return (x,k_f)




def f1(x):
    return -2*(6*x**2-6*x+1)+x**2*(1-x)**2

def f2(x):
    return -2*x**8*(66*x**2-110*x+45)+x**10*(1-x)**2

def f3(x):
    return -2*(66*x**2-22*x+1)*(1-x)**8+x**2*(1-x)**10

def FDM1(n,l,m):
    h=1/n
    x=np.linspace(0,1,n+2)
    A_h=np.zeros((n+2,n+2))
    A_h[0,0]=1
    A_h[n+1,n+1]=1
    
    for i in range(1,n+1):
        A_h[i,i-1]=-1/h**2
        A_h[i,i]=2/h**2+1
        A_h[i,i+1]=-1/h**2
    
    f_h=np.zeros(n+2)
    f_h[0]=0
    f_h[n+1]=0
    
    if(l==m==2):
      for i in range(1,n+1):
        f_h[i]=f1(x[i])
    else:
        if(l==10):
          for i in range(1,n+1):  
           f_h[i]=f2(x[i])
        else:
          for i in range(1,n+1):   
           f_h[i]=f3(x[i])
            
           
    
    x_0=np.zeros(n+2)
    u=CGM(A_h,f_h,x_0,1000,1.0e-14)
    x_i=np.linspace(0,1,10000)
    y_i=x_i**l*(1-x_i)**m
    plt.plot(x_i,y_i)
    for i in range(0,n+2):
        plt.scatter(x[i],u[i])
        
    plt.show()
    
    return u


#parametrul p indica ce matrice de preconditionare folosim

def FDM2(n,l,m,p):
    h=1/n
    x=np.linspace(0,1,n+2)
    A_h=np.zeros((n+2,n+2))
    A_h[0,0]=1
    A_h[n+1,n+1]=1
    
    for i in range(1,n+1):
        A_h[i,i-1]=-1/h**2
        A_h[i,i]=2/h**2+1
        A_h[i,i+1]=-1/h**2
    P=np.zeros((n+2,n+2))
    if(p==1):
       for i in range(0,n+2):
        P[i,i]=A_h[i,i]
    if(p==2):
        for i in range(0,n+2):
            for j in range(0,n+2):
                P[i,i]+=A_h[i,j]**2
            P[i,i]=mt.sqrt(P[i,i])
    if(p==3):
        P=np.tril(A_h,k=0)
    
    f_h=np.zeros(n+2)
    f_h[0]=0
    f_h[n+1]=0
    if(l==m==2):
      for i in range(1,n+1):
        f_h[i]=f1(x[i])
    else:
        if(l==10):
          for i in range(1,n+1):  
           f_h[i]=f2(x[i])
        else:
          for i in range(1,n+1):   
           f_h[i]=f3(x[i])
    
    x_0=np.zeros(n+2)
    u=PCGM(A_h,f_h,P,x_0,1000,1.0e-14)
    x_i=np.linspace(0,1,10000)
    y_i=x_i**l*(1-x_i)**m
    plt.plot(x_i,y_i)
    for i in range(0,n+2):
        plt.scatter(x[i],u[i])
        
    plt.show()
    
    return u

#teste
    
# FDM1(49,2,2)
# FDM1(99,2,2)
# FDM1(199,2,2)
# FDM1(399,2,2)
# FDM1(799,2,2)
# FDM1(49,10,2)
# FDM1(99,10,2)
# FDM1(199,10,2)
# FDM1(399,10,2)
# FDM1(799,10,2)
# FDM1(49,2,10)
# FDM1(99,2,10)
# FDM1(199,2,10)
# FDM1(399,2,10)
# FDM1(799,2,10)


    
#FDM2(49,2,2,1)
#FDM2(99,2,2,1)
#FDM2(199,2,2,1)
#FDM2(399,2,2,1)
#FDM2(799,2,2,1)
#FDM2(49,10,2,1)
#FDM2(99,10,2,1)
#FDM2(199,10,2,1)
#FDM2(399,10,2,1)
#FDM2(799,10,2,1)
#FDM2(49,2,10,1)
#FDM2(99,2,10,1)
#FDM2(199,2,10,1)
#FDM2(399,2,10,1)
#FDM2(799,2,10,1)


#FDM2(49,2,2,2)
#FDM2(99,2,2,2)
#FDM2(199,2,2,2)
#FDM2(399,2,2,2)
#FDM2(799,2,2,2)
#FDM2(49,10,2,2)
#FDM2(99,10,2,2)
#FDM2(199,10,2,2)
#FDM2(399,10,2,2)
#FDM2(799,10,2,2)
#FDM2(49,2,10,2)
#FDM2(99,2,10,2)
#FDM2(199,2,10,2)
#FDM2(399,2,10,2)
#FDM2(799,2,10,2)



#FDM2(49,2,2,3)
#FDM2(99,2,2,3)
#FDM2(199,2,2,3)
#FDM2(399,2,2,3)
#FDM2(799,2,2,3)
#FDM2(49,10,2,3)
#FDM2(99,10,2,3)
#FDM2(199,10,2,3)
#FDM2(399,10,2,3)
#FDM2(799,10,2,3)
#FDM2(49,2,10,3)
#FDM2(99,2,10,3)
#FDM2(199,2,10,3)
#FDM2(399,2,10,3)
#FDM2(799,2,10,3)




