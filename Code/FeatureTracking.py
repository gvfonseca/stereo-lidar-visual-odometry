import cv2
import numpy as np

class DemoFeatureTracker:
    def __init__(self, grid_rows=10, grid_cols=3, max_features_per_bucket=30):
        self.grid_rows = grid_rows
        self.grid_cols = grid_cols
        self.max_features_per_bucket = max_features_per_bucket
        
        self.feature_params = dict(maxCorners=self.max_features_per_bucket, qualityLevel=0.01, minDistance=10, blockSize=3, useHarrisDetector=True, k=0.04)                  
        self.lk_params = dict(winSize=(31, 31), maxLevel=4, criteria=(cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 30, 0.01))
                              
        self.old_gray = None
        self.p0 = None 
        
        self.feature_ids = None 
        self.next_feature_id = 0

        # Resample when feature count drops below this OR when after enough frames
        self.min_tracked_features = 300
        self.manual_resample_flag = False
    
    def manual_resample(self):
        self.manual_resample_flag = True

    def detect_features(self, gray_frame, tracking_mask=None):
        height, width = gray_frame.shape
        bucket_h = height // self.grid_rows
        bucket_w = width // self.grid_cols
        all_features = []
        
        for r in range(self.grid_rows):
            for c in range(self.grid_cols):
                y0, y1 = r * bucket_h, (r + 1) * bucket_h
                x0, x1 = c * bucket_w, (c + 1) * bucket_w
                
                roi = gray_frame[y0:y1, x0:x1]
                roi_mask = tracking_mask[y0:y1, x0:x1] if tracking_mask is not None else None
                
                p = cv2.goodFeaturesToTrack(roi, mask=roi_mask, **self.feature_params)
                
                if p is not None:
                    for point in p:
                        point[0][0] += x0
                        point[0][1] += y0
                    all_features.extend(p)
                    
        if len(all_features) > 0: 
            return np.array(all_features, dtype=np.float32)
        else: 
            return None

    def process_frame(self, frame_left, frame_right=None):
        frame_gray_left = cv2.cvtColor(frame_left, cv2.COLOR_BGR2GRAY)

        # Initialize points from cold start
        if self.old_gray is None or self.p0 is None:
            self.p0 = self.detect_features(frame_gray_left)
            num_new = len(self.p0)
            self.feature_ids = np.arange(self.next_feature_id, self.next_feature_id + num_new)
            self.next_feature_id += num_new
            self.old_gray = frame_gray_left.copy()
            
            # All freshly detected features get full confidence
            initial_confidences = np.ones(num_new, dtype=np.float32)
            return self.p0, None, self.feature_ids, initial_confidences
            
        # Temporal feature tracking
        p1, st, err = cv2.calcOpticalFlowPyrLK(self.old_gray, frame_gray_left, self.p0, None, **self.lk_params)
        
        st_flat = st.flatten()
        good_new = p1[st_flat == 1]
        good_old = self.p0[st_flat == 1]
        surviving_ids = self.feature_ids[st_flat == 1]
        
        # Confidence always max at this point (depth source confidence is handled later)
        confidences = np.ones(len(good_new), dtype=np.float32)
        
        self.p0 = good_new.reshape(-1, 1, 2)
        self.feature_ids = surviving_ids
        
        # Get new features when count drops below threshold or if manual resampling flag is activated (this helps to get new frames if some features are selected far away and are stale)
        if len(self.p0) < self.min_tracked_features or self.manual_resample_flag:
            self.manual_resample_flag = False
            mask = np.ones_like(frame_gray_left) * 255
            for pt in self.p0:
                cv2.circle(mask, (int(pt[0][0]), int(pt[0][1])), 10, 0, -1)
                
            new_features = self.detect_features(frame_gray_left, tracking_mask=mask)
            
            if new_features is not None:
                num_new = len(new_features)
                new_ids = np.arange(self.next_feature_id, self.next_feature_id + num_new)
                self.next_feature_id += num_new
                
                self.p0 = np.vstack((self.p0, new_features))
                self.feature_ids = np.concatenate((self.feature_ids, new_ids))
        
        self.old_gray = frame_gray_left.copy()
        
        return good_new, good_old, surviving_ids, confidences
    