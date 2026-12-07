! The material of the wall elements without one: that of the first wall
! the normal from the element's middle meets (an additional surface or
! another element with a material); the algorithm is described in
! solpsviewer/engine/wallheat.py (along_normals), the Python version with
! the same results. The elements are shared out among the OpenMP threads.

subroutine wall_normals(nb, na, r1, z1, r2, z2, ez, ea, et, iza, adds, &
                        ezo, eao, eto, nray, nnone)
  !f2py threadsafe
  ! r1 z1 r2 z2: the elements; ez ea et: Z (0 for none), mass and
  ! temperature of their materials; iza(j), adds(:, j): Z, then mass,
  ! temperature and the ends R1 Z1 R2 Z2 (cm) of additional surface j;
  ! ezo eao eto: the materials after; nray, nnone: the elements that got
  ! one, those left without
  implicit none
  integer, intent(in) :: nb, na, ez(nb), iza(na)
  real(8), intent(in) :: r1(nb), z1(nb), r2(nb), z2(nb), ea(nb), et(nb)
  real(8), intent(in) :: adds(6, na)
  integer, intent(out) :: ezo(nb), nray, nnone
  real(8), intent(out) :: eao(nb), eto(nb)
  integer :: ib, k, j, got, iray, inone
  real(8) :: el, xm, ym, ux, uy, best, s
  logical :: hit

  ezo = ez
  eao = ea
  eto = et
  iray = 0
  inone = 0
  !$omp parallel do schedule(dynamic) &
  !$omp private(ib, k, j, got, el, xm, ym, ux, uy, best, s, hit) &
  !$omp reduction(+:iray, inone) if (nb > 64)
  do ib = 1, nb
    if (ez(ib) > 0) cycle
    el = sqrt((r2(ib) - r1(ib))**2 + (z2(ib) - z1(ib))**2)
    if (el <= 0d0) then
      inone = inone + 1
      cycle
    end if
    xm = 0.5d0 * (r1(ib) + r2(ib))
    ym = 0.5d0 * (z1(ib) + z2(ib))
    ux = -(z2(ib) - z1(ib)) / el
    uy = (r2(ib) - r1(ib)) / el
    best = huge(1d0)
    got = 0
    do j = 1, na
      call wall_ray(xm, ym, ux, uy, 0.01d0 * adds(3, j), &
                    0.01d0 * adds(4, j), 0.01d0 * adds(5, j), &
                    0.01d0 * adds(6, j), hit, s)
      if (hit .and. (got == 0 .or. s < best)) then
        best = s
        got = -j
      end if
    end do
    do k = 1, nb
      if (ez(k) <= 0 .or. k == ib) cycle
      call wall_ray(xm, ym, ux, uy, r1(k), z1(k), r2(k), z2(k), hit, s)
      if (hit .and. (got == 0 .or. s < best)) then
        best = s
        got = k
      end if
    end do
    if (got < 0) then
      ezo(ib) = iza(-got)
      eao(ib) = adds(1, -got)
      eto(ib) = adds(2, -got)
      iray = iray + 1
    else if (got > 0) then
      ezo(ib) = ez(got)
      eao(ib) = ea(got)
      eto(ib) = et(got)
      iray = iray + 1
    else
      inone = inone + 1
    end if
  end do
  nray = iray
  nnone = inone
end subroutine wall_normals


subroutine wall_ray(x, y, ux, uy, ax, ay, bx, by, hit, t)
  !f2py threadsafe
  ! hit: the ray (x, y) + t (ux, uy), t > 1e-6, meets the segment a-b
  implicit none
  real(8), intent(in) :: x, y, ux, uy, ax, ay, bx, by
  logical, intent(out) :: hit
  real(8), intent(out) :: t
  real(8) :: dx, dy, den, s
  dx = bx - ax
  dy = by - ay
  den = ux * dy - uy * dx
  hit = .false.
  t = 0d0
  if (abs(den) <= 1d-14) return
  t = ((ax - x) * dy - (ay - y) * dx) / den
  s = ((ax - x) * uy - (ay - y) * ux) / den
  hit = t > 1d-6 .and. 0d0 <= s .and. s <= 1d0
end subroutine wall_ray
