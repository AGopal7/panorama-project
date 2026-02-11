import cv2
import numpy as np
import glob, os, sys

# ADD THIS: makes Python see /src folder
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.append(BASE_DIR)

from src.cylindrical import cylindrical_project


DATA_DIR = "data/raw"
OUT = "results/final_panorama.jpg"

def load():
    paths = sorted(glob.glob(os.path.join(DATA_DIR, "*.jpg")))
    imgs = [cv2.imread(p) for p in paths]
    names = [os.path.basename(p) for p in paths]
    return imgs, names

def match_H(a,b):
    g1 = cv2.cvtColor(a,cv2.COLOR_BGR2GRAY)
    g2 = cv2.cvtColor(b,cv2.COLOR_BGR2GRAY)

    sift = cv2.SIFT_create()
    k1,d1 = sift.detectAndCompute(g1,None)
    k2,d2 = sift.detectAndCompute(g2,None)

    bf = cv2.BFMatcher()
    knn = bf.knnMatch(d1,d2,k=2)

    good=[]
    for m,n in knn:
        if m.distance < 0.75*n.distance:
            good.append(m)

    if len(good)<20:
        return None

    p1=np.float32([k1[m.queryIdx].pt for m in good]).reshape(-1,1,2)
    p2=np.float32([k2[m.trainIdx].pt for m in good]).reshape(-1,1,2)

    H,_=cv2.findHomography(p2,p1,cv2.RANSAC,4)
    return H

def main():
    imgs,names = load()
    print("Loaded",names)

    # cylindrical first
    cyl=[]
    mask=[]
    for im in imgs:
        c,m = cylindrical_project(im,f=700)
        cyl.append(c)
        mask.append(m)

    n=len(cyl)
    center=n//2

    H_to_center=[np.eye(3) for _ in range(n)]

    # left
    for i in range(center-1,-1,-1):
        H = match_H(cyl[i],cyl[i+1])
        H_to_center[i] = H_to_center[i+1] @ np.linalg.inv(H)

    # right
    for i in range(center+1,n):
        H = match_H(cyl[i],cyl[i-1])
        H_to_center[i] = H_to_center[i-1] @ H

    # canvas
    corners=[]
    for im,H in zip(cyl,H_to_center):
        h,w=im.shape[:2]
        c=np.float32([[0,0],[w,0],[w,h],[0,h]]).reshape(-1,1,2)
        wc=cv2.perspectiveTransform(c,H)
        corners.append(wc)

    pts=np.vstack(corners).reshape(-1,2)
    minx,miny=np.floor(pts.min(axis=0)).astype(int)
    maxx,maxy=np.ceil(pts.max(axis=0)).astype(int)

    T=np.array([[1,0,-minx],[0,1,-miny],[0,0,1]])

    W=maxx-minx
    Hh=maxy-miny

    pano=np.zeros((Hh,W,3),dtype=np.uint8)

    for im,m,H in zip(cyl,mask,H_to_center):
        M=T@H
        w=cv2.warpPerspective(im,M,(W,Hh))
        wm=cv2.warpPerspective(m,M,(W,Hh))
        w[wm==0]=0
        pano=np.maximum(pano,w)

    cv2.imwrite(OUT,pano)
    print("Saved:",OUT)

if __name__=="__main__":
    main()
