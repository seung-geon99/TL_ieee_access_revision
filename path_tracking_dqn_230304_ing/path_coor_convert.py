"""
Created on Sat May 27 20:15:20 2023

@author: tmdrj
"""
from pykml import parser
from pyproj import Proj, transform

def convert_kml_to_coordinates(kml_file_path):
    coordinates = []
    with open(kml_file_path, 'rb') as f:
        root = parser.parse(f).getroot()
        placemarks = root.Document.Placemark
        for placemark in placemarks:
            coords = placemark.LineString.coordinates.text.strip()
            coord_list = coords.split()
            for coord in coord_list:
                lng, lat, _ = coord.split(',')
                coordinates.append((float(lng), float(lat)))

    return coordinates

def convert_coordinates_to_xy(coordinates, source_epsg, target_epsg):
    source_proj = Proj(init=f"EPSG:{source_epsg}")
    target_proj = Proj(init=f"EPSG:{target_epsg}")
    ref_x, ref_y = transform(source_proj, target_proj, coordinates[0][0], coordinates[0][1])
    
    xy_coordinates = [(0, 0)]
    for coordinate in coordinates[1:]:
        x, y = transform(source_proj, target_proj, coordinate[0], coordinate[1])
        xy_coordinates.append((x - ref_x, y - ref_y))
    
    return xy_coordinates

# KML 파일 경로
kml_file_path = 'D:/ysg/dqn/google_path/path_5.kml'  # KML 파일.

# KML 데이터를 좌표로 변환
coordinates = convert_kml_to_coordinates(kml_file_path)

# 좌표를 x, y 좌표로 변환 (예시: WGS84 위경도 좌표를 UTM 좌표로 변환)
source_epsg = 4326  # WGS84 좌표계 (위도/경도)
target_epsg = 32652  # UTM 좌표계 (예시로 UTM Zone 52N을 사용)
xy_coordinates = convert_coordinates_to_xy(coordinates, source_epsg, target_epsg)

# 변환된 x, y 좌표 출력 (둘째 자리까지)
for coordinate in xy_coordinates:
    print(f"{coordinate[0]:.2f},", end=" ")
print()
for coordinate in xy_coordinates:
    print(f"{coordinate[1]:.2f},", end=" ")
    
    
 
