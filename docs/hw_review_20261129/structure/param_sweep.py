"""몸통 반지름 r(hip yaw 축 반지름)·다리 길이·yaw 범위를 바꿀 때 핵심 지표 손계산 (2026-11-29).
기준: r 0.074, yaw->pitch 0.037, 허벅지 0.044, 정강이 0.072 (다리 0.153), 질량 0.901 kg (yaw 위 질량 0.805).
모두 정적·기하 근사. 충돌·발 패드 크기·정책 동작은 넣지 않았다.
"""
import math
g = 9.81
D = math.radians
R0, LY, LT, LS = 0.074, 0.037, 0.044, 0.072

def leg(lt=LT, ls=LS):
  return LY + lt + ls

print("1) 2족 한 발 지지: 지지 yaw 정적 토크 = m_위 g r sin36 (COM이 두 hip 가운데일 때)")
for r in (0.074, 0.065, 0.055, 0.045):
  d = r * math.sin(D(36))
  print(f"   r {r:.3f}: hip 옆 간격 {d*1000:.1f} mm, 두 발 간격 {2*d*1000:.0f} mm, "
        f"토크 0 kg {0.805*g*d:.3f} / +0.1 kg {0.905*g*d:.3f} / +0.3 kg {1.105*g*d:.3f} N·m")

print("2) 2족 COM 높이 h ≈ r cos36 + 다리 − 4 mm, 넘어짐 시간 sqrt(h/g), 앞뒤 정적 기울기 한계 atan(a/h)")
for r, lt, ls in ((0.074, LT, LS), (0.074, LT, 0.090), (0.074, 0.060, 0.090), (0.060, LT, LS), (0.060, LT, 0.090)):
  h = r * math.cos(D(36)) + leg(lt, ls) - 0.004
  lim = " / ".join(f"a{a*1000:.0f} {math.degrees(math.atan(a/h)):.1f}°" for a in (0.0198, 0.030, 0.040))
  print(f"   r {r:.3f} 허벅지 {lt:.3f} 정강이 {ls:.3f}: h {h:.3f} m, sqrt(h/g) {math.sqrt(h/g)*1000:.0f} ms, {lim}")

print("3) 2족에서 옆 공중 다리를 곧게 펴서 내릴 때 발끝 최저 높이 = 1.118 r + L (1 − cos(108° − yaw))")
for r in (0.074, 0.055):
  for ymax in (74, 90, 108):
    L = leg()
    print(f"   r {r:.3f} yaw 한계 {ymax}°: {(1.118*r + L*(1-math.cos(D(108-ymax))))*1000:.0f} mm (곧은 다리, 패드 제외)")

print("4) 2족 원판 위쪽에서 옆 다리 발바닥 중심을 위 중심선에 모으는 데 필요한 yaw = 72° + asin(0.951 r / L)")
for r in (0.074, 0.055):
  for L in (0.153, 0.190, 0.250):
    print(f"   r {r:.3f} 다리 {L:.3f}: {72 + math.degrees(math.asin(0.951*r/L)):.0f}°")

print("5) 세 다리 보행(이웃 쌍만 남는 걸음): 두 발이 몸 중심을 사이에 두려면 각 발의 각도 이동 θ ≥ 54° 필요")
print("   θ = atan2(ρ sin y, r + ρ cos y), ρ = 발바닥 평평할 때 yaw 축에서 발까지 최대 수평 거리 (= 0.037 + 허벅지)")
for r in (0.074, 0.060, 0.050):
  for lt in (0.044, 0.065):
    rho = LY + lt
    s = " / ".join(f"yaw {y}° {math.degrees(math.atan2(rho*math.sin(D(y)), r + rho*math.cos(D(y)))):.0f}°" for y in (74, 90, 110))
    print(f"   r {r:.3f} 허벅지 {lt:.3f} (ρ {rho:.3f}): {s}")

print("6) 5족 서기 pitch 정적 토크(수직력만, 다리당 W/5) ≈ W/5 × 허벅지 cos(0.3)  [정강이 수직]")
for lt in (0.044, 0.055, 0.065):
  print(f"   허벅지 {lt:.3f}: {0.901*g/5 * lt*math.cos(0.3):.3f} N·m (배 밑 높이는 정강이 길이와 1:1)")
