"""OpenCV Zoo MediaPipe models via ONNX Runtime. Input is already mirrored RGB."""
import numpy as np

def classify(points):
    # Supply missing category hints from geometry. The simulator then applies
    # its existing pixel-space tests, including the index direction thresholds.
    p = np.asarray(points)
    palm = max(math.dist(p[0],p[9]),1.)
    raised = [math.dist(p[0],p[t])>math.dist(p[0],p[t-2])+.12*palm
              and math.dist(p[t-3],p[t])>.42*palm for t in (8,12,16,20)]
    label = ''
    if not any(raised):
        dx,dy = (p[4]-p[2])/palm
        if -dy>max(.42,1.1*abs(dx)) and p[4,1]<min(p[5:,1])-.09*palm:
            label = 'Thumb_Up'
        elif abs(dy)<.52 and math.dist(p[4],p[5])<.9*palm:
            label = 'Closed_Fist'
    code = hand_command(label,1.,points)
    return code if code in ('forward','left','right','start','stop','cancel') else 'unknown'

class Detector:
    def __init__(self):
        import onnxruntime as ort
        import cv2
        self.cv = cv2
        opts = ort.SessionOptions()
        opts.intra_op_num_threads = 2
        opts.inter_op_num_threads = 1
        def load(stem):
            buf = pkgutil.get_data('assets',stem+'_mediapipe_2023feb.onnx')
            return ort.InferenceSession(buf,sess_options=opts,providers=['CPUExecutionProvider'])
        self.palm = load('palm_detection')
        self.pose = load('handpose_estimation')
        self.anchors = np.array([((x+.5)/n,(y+.5)/n)
            for n,reps in ((24,2),(12,6)) for y in range(n) for x in range(n)
            for _ in range(reps)],dtype=np.float32)

    def palms(self,rgb):
        h,w = rgb.shape[:2]
        scale = 192./max(h,w)
        offset = np.array([192-w*scale,192-h*scale])*.5
        affine = np.array([[scale,0,offset[0]],[0,scale,offset[1]]])
        patch = self.cv.warpAffine(rgb,affine,(192,192))
        boxes,scores = self.palm.run(None,{'input_1':patch[None].astype(np.float32)/255.})
        scores = scores.reshape(-1)
        selected = []
        for i in np.argsort(-scores)[:40]:
            if scores[i]<.62: # logit, probability about 0.65
                break
            row = boxes[0,i]
            origin = self.anchors[i]*192.-offset
            center = (row[:2]+origin)/scale
            width = max(row[2:4])/scale
            if width<12 or any(math.dist(center,c)<.75*max(width,v) for c,v,_ in selected):
                continue
            keypoints = (row[4:].reshape(7,2)+origin)/scale
            selected.append((center,width,keypoints))
            if len(selected)==3:
                break
        return selected

    def landmarks(self,rgb,center,width,k):
        # Rotate the wrist-to-middle axis upward, take an enlarged square,
        # then return landmarks to the original mirrored image.
        up = k[2]-k[0]
        norm = np.linalg.norm(up)
        if norm<3:
            return None
        x,y = up/norm
        rot = np.array([[-y,x],[-x,-y]])
        pos = (k-center)@rot.T
        span = np.ptp(pos,axis=0)
        side = max(3.*max(span),2.2*width)
        mid = (pos.max(axis=0)+pos.min(axis=0))*.5
        mid[1] -= .4*span[1]
        matrix = np.column_stack((rot,-rot@center-mid))*(224./side)
        matrix[:,2] += 112.
        crop = self.cv.warpAffine(rgb,matrix,(224,224))
        coords,conf,_,_ = self.pose.run(None,{'input_1':crop[None].astype(np.float32)/255.})
        if float(conf[0,0])<.66:
            return None
        pts = coords.reshape(21,3)[:,:2]
        return ((pts-112.)*(side/224.)+mid)@rot+center

    def read(self,rgb):
        hands = []
        for palm in self.palms(rgb):
            points = self.landmarks(rgb,*palm)
            if points is not None:
                hands.append(points)
        if len(hands)!=1:
            return ('multi' if hands else 'none'),hands
        return classify(hands[0]),hands
