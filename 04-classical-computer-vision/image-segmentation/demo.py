import cv2, numpy as np

def main():
    image=np.zeros((220,300,3),np.uint8); cv2.circle(image,(105,110),55,(220,220,220),-1); cv2.circle(image,(190,110),48,(180,180,180),-1)
    gray=cv2.cvtColor(image,cv2.COLOR_BGR2GRAY); _,binary=cv2.threshold(gray,0,255,cv2.THRESH_BINARY+cv2.THRESH_OTSU); k=np.ones((3,3),np.uint8)
    bg=cv2.dilate(binary,k,iterations=3); dist=cv2.distanceTransform(binary,cv2.DIST_L2,5); _,fg=cv2.threshold(dist,.45*dist.max(),255,0); fg=np.uint8(fg)
    unknown=cv2.subtract(bg,fg); count,markers=cv2.connectedComponents(fg); markers+=1; markers[unknown==255]=0
    result=image.copy(); markers=cv2.watershed(result,markers); result[markers==-1]=(0,0,255)
    cv2.imwrite('otsu-mask.png',binary); cv2.imwrite('watershed-boundaries.png',result); print('Foreground marker components:',count-1)
if __name__=='__main__': main()
