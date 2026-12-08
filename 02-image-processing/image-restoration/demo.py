import cv2, numpy as np

def main():
    rng=np.random.default_rng(5); clean=np.full((180,240,3),120,np.uint8); cv2.putText(clean,'CV',(65,125),cv2.FONT_HERSHEY_SIMPLEX,2,(240,240,240),4)
    noisy=np.clip(clean.astype(float)+rng.normal(0,18,clean.shape),0,255).astype(np.uint8)
    den=cv2.fastNlMeansDenoisingColored(noisy,None,10,10,7,21)
    damaged=clean.copy(); mask=np.zeros(clean.shape[:2],np.uint8); cv2.line(damaged,(90,50),(150,145),(0,0,0),7); cv2.line(mask,(90,50),(150,145),255,7)
    restored=cv2.inpaint(damaged,mask,5,cv2.INPAINT_TELEA)
    cv2.imwrite('denoised.png',den); cv2.imwrite('inpainted.png',restored); print('Saved denoised.png and inpainted.png.')
if __name__=='__main__': main()
