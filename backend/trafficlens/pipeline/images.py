"""Optional native-resolution image for rider crops, separate from detection pixels."""
import base64

import cv2


def attribute_source(image, settings):
    if not settings.rider_attributes or image.shape[1] <= settings.frame_max_width:
        return ""
    ok, jpeg = cv2.imencode('.jpg', image, [cv2.IMWRITE_JPEG_QUALITY, settings.frame_jpeg_quality])
    if not ok:
        raise ValueError('Không mã hóa được ảnh nguồn cho thuộc tính người.')
    return base64.b64encode(jpeg).decode()
