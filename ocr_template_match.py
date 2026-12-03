from imutils import contours
import numpy as np
import argparse
import imutils
import cv2
import myutils

resizeY = 57
resizeX = 88

ap = argparse.ArgumentParser()
ap.add_argument("-i", "--image", required=True, help="输入一张银行卡图片")
ap.add_argument("-t", "--template", required=True, help="输入一张模板图片")
args = vars(ap.parse_args())

First_NUMBER = {
    "3": "AmericanExpress",
    "4": "Visa",
    "5": "Mastercard",
    "6": "Discover Card",
}


def cv_show(name, img):
    cv2.imshow(name, img)
    cv2.waitKey(0)
    cv2.destroyAllWindows()


def Color2Gray2Binary_inv(img):
    # 灰度图像
    ref = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    cv_show("gray", ref)

    # 二值图像（反二值化，数字为白色）
    ref = cv2.threshold(ref, 10, 255, cv2.THRESH_BINARY_INV)[1]
    cv_show("binary_inv", ref)
    return ref


# 读取模板
img = cv2.imread(args["template"])
if img is None:
    raise FileNotFoundError("模板图片读取失败，请检查路径")
cv_show("template", img)

ref = Color2Gray2Binary_inv(img)

# 计算轮廓（兼容 OpenCV 3/4）
refCnts = cv2.findContours(ref.copy(), cv2.RETR_EXTERNAL,
                           cv2.CHAIN_APPROX_SIMPLE)[-2]

# 在原图上展示轮廓
img_copy = img.copy()
cv2.drawContours(img_copy, refCnts, -1, (0, 0, 255), 3)
cv_show("template contours", img_copy)
print(f"模板内数字轮廓数量：{len(refCnts)}")

# 从左到右排序
refCnts = myutils.sort_contours(refCnts, method="left-to-right")[0]

digits = {}

# 遍历模板轮廓，得到每个数字的模板 ROI
for (i, c) in enumerate(refCnts):
    (x, y, w, h) = cv2.boundingRect(c)
    roi = ref[y:y + h, x:x + w]
    roi = cv2.resize(roi, (resizeY, resizeX))
    digits[i] = roi

# 初始化卷积核
rectKernel = cv2.getStructuringElement(cv2.MORPH_RECT, (9, 3))
sqKernel = cv2.getStructuringElement(cv2.MORPH_RECT, (5, 5))

# 读取待识别银行卡
image = cv2.imread(args["image"])
if image is None:
    raise FileNotFoundError("银行卡图片读取失败，请检查路径")
cv_show("image", image)

image = myutils.resize(image, width=300)
gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
cv_show("gray", gray)

# 礼帽操作，突出更明亮的区域
tophat = cv2.morphologyEx(gray, cv2.MORPH_TOPHAT, rectKernel)
cv_show("tophat", tophat)

# 计算 x 方向梯度
gradX = cv2.Sobel(tophat, ddepth=cv2.CV_32F, dx=1, dy=0, ksize=-1)
gradX = np.absolute(gradX)
(minVal, maxVal) = (np.min(gradX), np.max(gradX))
gradX = 255 * ((gradX - minVal) / (maxVal - minVal))
gradX = gradX.astype("uint8")

print(np.array(gradX).shape)
cv_show("gradX", gradX)

# 闭操作，把数字连成块
gradX = cv2.morphologyEx(gradX, cv2.MORPH_CLOSE, rectKernel)
cv_show("gradX closed", gradX)

# Otsu 二值化
thresh = cv2.threshold(gradX, 0, 255,
                       cv2.THRESH_BINARY | cv2.THRESH_OTSU)[1]
cv_show("thresh", thresh)

# 计算银行卡上的候选区域轮廓
threshCnts = cv2.findContours(thresh.copy(), cv2.RETR_EXTERNAL,
                              cv2.CHAIN_APPROX_SIMPLE)[-2]

cnts = threshCnts
cur_img = image.copy()
cv2.drawContours(cur_img, cnts, -1, (0, 0, 255), 3)
cv_show("all contours", cur_img)

locs = []

# 筛选符合信用卡号组比例的轮廓
for c in cnts:
    (x, y, w, h) = cv2.boundingRect(c)
    ar = w / float(h)

    if 2.5 < ar < 4.0:
        if (40 < w < 55) and (10 < h < 20):
            locs.append((x, y, w, h))

# 从左到右排序
locs = sorted(locs, key=lambda x: x[0])
output = []

for (i, (gX, gY, gW, gH)) in enumerate(locs):
    groupOutput = []

    # 根据坐标提取每一组
    group = gray[gY - 5:gY + gH + 5, gX - 5:gX + gW + 5]
    cv_show("group", group)

    # 二值化
    group = cv2.threshold(group, 0, 255,
                          cv2.THRESH_BINARY | cv2.THRESH_OTSU)[1]
    cv_show("group binary", group)

    # 计算每一组里每个数字的轮廓
    digitCnts = cv2.findContours(group.copy(), cv2.RETR_EXTERNAL,
                                 cv2.CHAIN_APPROX_SIMPLE)[-2]
    digitCnts = contours.sort_contours(digitCnts,
                                       method="left-to-right")[0]

    for c in digitCnts:
        (x, y, w, h) = cv2.boundingRect(c)
        roi = group[y:y + h, x:x + w]
        roi = cv2.resize(roi, (resizeY, resizeX))
        cv_show("roi", roi)

        # 计算匹配得分
        scores = []
        for (digit, digitROI) in digits.items():
            result = cv2.matchTemplate(roi, digitROI, cv2.TM_CCOEFF)
            (_, score, _, _) = cv2.minMaxLoc(result)
            scores.append(score)

        groupOutput.append(str(np.argmax(scores)))

    # 画出框和识别结果
    cv2.rectangle(image, (gX - 5, gY - 5),
                  (gX + gW + 5, gY + gH + 5), (0, 0, 255), 1)
    cv2.putText(image, "".join(groupOutput), (gX, gY - 15),
                cv2.FONT_HERSHEY_SIMPLEX, 0.65, (0, 0, 255), 2)
    output.extend(groupOutput)

print("信用卡类型：{}".format(First_NUMBER[output[0]]))
print("信用卡号码#：{}".format("".join(output)))
cv_show("Image", image)