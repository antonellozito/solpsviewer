! Atomic data tables evaluated on the cells: the bilinear interpolation
! of a log10 table in (log10 Te, log10 ne) with its extrapolation modes;
! the Python versions, with the same results, are in
! solpsviewer/engine/atomic.py.

subroutine table_rates(ncv, nt, nd, tab, mode, dtev, ddens, te, ne, qe, &
                       coefficient, out)
  !f2py threadsafe
  ! out: int2d at log10(te/qe) and log10(ne/1e6); with coefficient /= 0
  ! 10**(value-6) (cm3/s to m3/s)
  implicit none
  integer, intent(in) :: ncv, nt, nd, mode, coefficient
  real(8), intent(in) :: tab(nt, nd), dtev(nt), ddens(nd)
  real(8), intent(in) :: te(ncv), ne(ncv), qe
  real(8), intent(out) :: out(ncv)
  real(8), external :: int2d
  real(8) :: v
  integer :: i
  !$omp parallel do private(v) if (ncv > 20000)
  do i = 1, ncv
    v = int2d(nt, nd, tab, mode, dtev, ddens, log10(te(i) / qe), &
              log10(ne(i) / 1.0d6))
    if (coefficient /= 0) then
      out(i) = 10.0d0 ** (v - 6.0d0)
    else
      out(i) = v
    end if
  end do
end subroutine table_rates


real(8) function int2d(nt, nd, tab, mode, temp, dens, rtemp, rdens)
  !f2py threadsafe
  ! Bilinear in the table, linear outside; mode 1: the growth outside
  ! capped at 1.5 per table step beyond the edge, mode 2: the edge value.
  use, intrinsic :: ieee_arithmetic, only: ieee_fma
  implicit none
  integer, intent(in) :: nt, nd, mode
  real(8), intent(in) :: tab(nt, nd), temp(nt), dens(nd), rtemp, rdens
  integer, external :: ipos
  integer :: it, in
  real(8) :: ft, fd, fratio, edge
  it = max(1, min(ipos(nt, temp, rtemp), nt - 1))
  in = max(1, min(ipos(nd, dens, rdens), nd - 1))
  ft = (rtemp - temp(it)) / (temp(it + 1) - temp(it))
  fd = (rdens - dens(in)) / (dens(in + 1) - dens(in))
  int2d = corners(ft, fd)
  if (mode > 0) then
    if (ft < 0d0 .or. ft > 1d0 .or. fd < 0d0 .or. fd > 1d0) then
      fratio = 0d0
      if (ft < 0d0) fratio = fratio - ft
      if (ft > 1d0) fratio = fratio + (ft - 1d0)
      if (fd < 0d0) fratio = fratio - fd
      if (fd > 1d0) fratio = fratio + (fd - 1d0)
      edge = corners(min(max(ft, 0d0), 1d0), min(max(fd, 0d0), 1d0))
      if (mode == 1) then
        int2d = min(int2d, ieee_fma(1.5d0, fratio, edge))
      else if (mode == 2) then
        int2d = edge
      end if
    end if
  end if

contains

  real(8) function corners(a, b)
    real(8), intent(in) :: a, b
    real(8) :: s
    s = ieee_fma((1d0 - a) * (1d0 - b), tab(it, in), &
                 a * (1d0 - b) * tab(it + 1, in))
    s = ieee_fma(a * b, tab(it + 1, in + 1), s)
    corners = ieee_fma((1d0 - a) * b, tab(it, in + 1), s)
  end function corners

end function int2d


integer function ipos(n, vals, val)
  !f2py threadsafe
  ! 0 below the table, n+1 above it, else the lower index of the binary
  ! search (the index itself on an exact hit)
  implicit none
  integer, intent(in) :: n
  real(8), intent(in) :: vals(n), val
  integer :: lo, hi, mid
  if (val < vals(1)) then
    ipos = 0
  else if (val > vals(n)) then
    ipos = n + 1
  else
    lo = 1
    hi = n
    do
      mid = (lo + hi) / 2
      if (val < vals(mid)) then
        hi = mid
      else if (val > vals(mid)) then
        lo = mid
      else
        ipos = mid
        return
      end if
      if (hi - lo <= 1) exit
    end do
    ipos = lo
  end if
end function ipos
