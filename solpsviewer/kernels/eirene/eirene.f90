! The quantities b2plot derives from the EIRENE triangles and fort.46; the
! Python versions, with the same results, are in solpsviewer/engine/eirene.py.

subroutine triangle_geometry(nknot, ntri, x, y, corners, isymm, width, &
                             area, vol, cr, cz)
  !f2py threadsafe
  ! Area (the product of the first edge pair fused with the cross term),
  ! volume (2 pi times the mean x or y for isymm 1, 2 or 3, 4, the width
  ! for a slab), centroid.
  use, intrinsic :: ieee_arithmetic, only: ieee_fma
  implicit none
  integer, intent(in) :: nknot, ntri, isymm
  integer, intent(in) :: corners(ntri, 3)
  real(8), intent(in) :: x(nknot), y(nknot), width
  real(8), intent(out) :: area(ntri), vol(ntri), cr(ntri), cz(ntri)
  real(8), parameter :: pi = 3.141592653589793238462643383280d0
  integer :: i, a, b, c
  !$omp parallel do private(a, b, c)
  do i = 1, ntri
    a = corners(i, 1)
    b = corners(i, 2)
    c = corners(i, 3)
    area(i) = 0.5d0 * abs(ieee_fma(x(b) - x(a), y(c) - y(a), &
                                   -((y(b) - y(a)) * (x(c) - x(a)))))
    cr(i) = (x(a) + x(b) + x(c)) / 3d0
    cz(i) = (y(a) + y(b) + y(c)) / 3d0
    if (isymm == 0) then
      vol(i) = area(i) * width
    else if (isymm == 1 .or. isymm == 2) then
      vol(i) = area(i) * 2d0 * pi * (x(a) + x(b) + x(c)) / 3d0
    else
      vol(i) = area(i) * 2d0 * pi * (y(a) + y(b) + y(c)) / 3d0
    end if
  end do
end subroutine triangle_geometry


subroutine neutral_moments(what, n, ntri, pden, other, mass, out)
  !f2py threadsafe
  ! From the fort.46 fields (cm^-3, eV.cm^-3, g.cm^-2.s^-1) of n species
  ! with masses (kg): what 0 velocity other/pden/(mass 1000)/100 (0 where
  ! pden <= 0), 1 temperature 2/3 other/pden (0 where pden <= 0), 2
  ! pressure 2/3 other 1e6 e, 3 particle flux density other 10/mass.
  implicit none
  integer, intent(in) :: what, n, ntri
  real(8), intent(in) :: pden(n, ntri), other(n, ntri), mass(n)
  real(8), intent(out) :: out(n, ntri)
  real(8), parameter :: qe = 1.602176634d-19
  integer :: i, s
  !$omp parallel do private(s)
  do i = 1, ntri
    do s = 1, n
      select case (what)
      case (0)
        out(s, i) = 0d0
        if (pden(s, i) > 0d0) out(s, i) = other(s, i) / pden(s, i) / &
                                          (mass(s) * 1000d0) / 100d0
      case (1)
        out(s, i) = 0d0
        if (pden(s, i) > 0d0) out(s, i) = 2d0 / 3d0 * other(s, i) / pden(s, i)
      case (2)
        out(s, i) = 2d0 / 3d0 * other(s, i) * 1d6 * qe
      case default
        out(s, i) = other(s, i) * 10d0 / mass(s)
      end select
    end do
  end do
end subroutine neutral_moments


subroutine cell_average(ncv, nz, nin, ntri, first, order, values, out)
  !f2py threadsafe
  ! The mean of the triangles of each cell, added in triangle order
  ! (order: the nin triangles inside cells sorted by cell, then by number;
  ! first: where each cell's triangles start in order, ncv + 1 entries);
  ! 0 for cells without triangles.
  implicit none
  integer, intent(in) :: ncv, nz, nin, ntri
  integer, intent(in) :: first(ncv + 1), order(nin)
  real(8), intent(in) :: values(ntri, nz)
  real(8), intent(out) :: out(ncv, nz)
  integer :: ic, k, p, n
  real(8) :: s
  !$omp parallel do private(k, p, n, s)
  do ic = 1, ncv
    n = first(ic + 1) - first(ic)
    do k = 1, nz
      s = 0d0
      do p = first(ic), first(ic + 1) - 1
        s = s + values(order(p), k)
      end do
      if (n > 0) s = s / n
      out(ic, k) = s
    end do
  end do
end subroutine cell_average


subroutine cells_to_triangles(ncv, nz, ntri, ixtri, values, out)
  !f2py threadsafe
  ! The value of its cell in each triangle (ixtri, from 1), 0 in the
  ! triangles outside the cells.
  implicit none
  integer, intent(in) :: ncv, nz, ntri
  integer, intent(in) :: ixtri(ntri)
  real(8), intent(in) :: values(ncv, nz)
  real(8), intent(out) :: out(ntri, nz)
  integer :: i, k
  !$omp parallel do private(k) if (ntri > 10000)
  do i = 1, ntri
    do k = 1, nz
      if (ixtri(i) > 0) then
        out(i, k) = values(ixtri(i), k)
      else
        out(i, k) = 0d0
      end if
    end do
  end do
end subroutine cells_to_triangles
