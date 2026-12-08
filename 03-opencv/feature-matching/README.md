# Feature Matching

Feature matching compares local descriptors between images. Brute-force Hamming distance suits binary ORB descriptors; Lowe's ratio test rejects ambiguous matches. For geometric verification, estimate a homography with RANSAC and inspect inlier count.
