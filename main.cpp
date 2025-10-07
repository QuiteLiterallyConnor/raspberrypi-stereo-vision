#include <opencv2/opencv.hpp>
#include <iostream>
#include <chrono>

using namespace cv;
using namespace std;
using namespace std::chrono;

int main() {
    cout << "Stereo Depth + Segmentation (Cam1-Centered)" << endl;

    // ------------------- Load grayscale frames -------------------
    Mat cam1_0000 = imread("cam1_0000.jpg", IMREAD_GRAYSCALE);
    Mat cam1_0002 = imread("cam1_0002.jpg", IMREAD_GRAYSCALE);
    Mat cam2_0000 = imread("cam2_0000.jpg", IMREAD_GRAYSCALE);
    Mat cam2_0002 = imread("cam2_0002.jpg", IMREAD_GRAYSCALE);
    Mat cam3_0000 = imread("cam3_0000.jpg", IMREAD_GRAYSCALE);
    Mat cam3_0002 = imread("cam3_0002.jpg", IMREAD_GRAYSCALE);

    if (cam1_0000.empty() || cam1_0002.empty() ||
        cam2_0000.empty() || cam2_0002.empty() ||
        cam3_0000.empty() || cam3_0002.empty()) {
        cerr << "Failed to load one or more images." << endl;
        return -1;
    }

    // ------------------- Stereo disparity (Cam1-centered) -------------------
    Ptr<StereoBM> stereo = StereoBM::create(64, 15);

    auto t1 = high_resolution_clock::now();
    Mat disp12, disp13;
    stereo->compute(cam1_0000, cam2_0000, disp12);
    stereo->compute(cam1_0000, cam3_0000, disp13);
    auto t2 = high_resolution_clock::now();
    cout << "[TIMER] Stereo disparity total: " 
         << duration_cast<milliseconds>(t2 - t1).count() << " ms" << endl;

    // Convert to CV_32F
    Mat disp12f, disp13f;
    disp12.convertTo(disp12f, CV_32F);
    disp13.convertTo(disp13f, CV_32F);

    // ------------------- Fuse disparities -------------------
    Mat fusedDisparity = 0.5 * (disp12f + disp13f);

    // Normalize for visualization
    Mat fused8U;
    normalize(fusedDisparity, fused8U, 0, 255, NORM_MINMAX, CV_8U);

    imwrite("fused_disparity_cam1_centered.jpg", fused8U);
    cout << "[OK] Fused disparity centered on Cam1 saved." << endl;

    Mat segmented;

    // Lower threshold drastically to detect even slight disparity changes
    threshold(fused8U, segmented, 5, 255, THRESH_BINARY);

    // Preserve even small blobs but clean up noise lightly
    morphologyEx(segmented, segmented, MORPH_OPEN, Mat(), Point(-1, -1), 1);
    morphologyEx(segmented, segmented, MORPH_CLOSE, Mat(), Point(-1, -1), 2);

    // Aggressive dilation to merge nearby pixels and grow bounding regions
    dilate(segmented, segmented, getStructuringElement(MORPH_RECT, Size(9, 9)));

    Mat labels, stats, centroids;
    int nLabels = connectedComponentsWithStats(segmented, labels, stats, centroids);

    // Convert disparity to color for visualization
    Mat boxedSeg;
    cvtColor(fused8U, boxedSeg, COLOR_GRAY2BGR);

    for (int i = 1; i < nLabels; ++i) {
        int x = stats.at<int>(i, CC_STAT_LEFT);
        int y = stats.at<int>(i, CC_STAT_TOP);
        int w = stats.at<int>(i, CC_STAT_WIDTH);
        int h = stats.at<int>(i, CC_STAT_HEIGHT);
        int area = stats.at<int>(i, CC_STAT_AREA);

        // Detect even the tiniest regions (optional: comment this out to keep absolutely everything)
        if (area < 5) continue;

        // Much larger padding for visual emphasis
        int pad = 15;
        x = max(0, x - pad);
        y = max(0, y - pad);
        w = min(boxedSeg.cols - x, w + pad * 2);
        h = min(boxedSeg.rows - y, h + pad * 2);

        rectangle(boxedSeg, Rect(x, y, w, h), Scalar(0, 0, 255), 3);
        putText(boxedSeg, "Clump " + to_string(i), Point(x, max(0, y - 8)),
                FONT_HERSHEY_SIMPLEX, 0.6, Scalar(0, 255, 0), 2);
    }

    imwrite("segmented_clumps_cam1_centered.jpg", boxedSeg);
    cout << "[OK] Ultra-sensitive segmentation with large bounding boxes saved." << endl;


    return 0;
}
