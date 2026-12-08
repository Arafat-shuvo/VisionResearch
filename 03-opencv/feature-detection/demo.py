import cv2, numpy as np

def main():
    image=np.zeros((220,300),np.uint8); cv2.rectangle(image,(40,35),(250,180),180,3); cv2.line(image,(40,35),(250,180),255,3)
    response=cv2.cornerHarris(np.float32(image),2,3,.04); vis=cv2.cvtColor(image,cv2.COLOR_GRAY2BGR); vis[response>.01*response.max()]=(0,0,255)
    orb=cv2.ORB_create(nfeatures=300); keypoints,_=orb.detectAndCompute(image,None); out=cv2.drawKeypoints(vis,keypoints,None,color=(0,255,0))
    cv2.imwrite('harris-corners.png',vis); cv2.imwrite('orb-keypoints.png',out); print('ORB keypoints:',len(keypoints))
if __name__=='__main__': main()
