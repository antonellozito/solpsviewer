! The line emission of a charge state from a Summers table (log10
! coefficients in log10 T and log10 n); the Python version, with the
! same results, is solpsviewer/engine/summers.py (lines).

subroutine summers_lines(nt, nd, tab, dtev, ddens, n, at, ad, ne, na, pi, &
                         out)
  !f2py threadsafe
  ! ne na 1e-6 10**coefficient / (4 pi) at log10 T = at, log10 n = ad
  implicit none
  integer, intent(in) :: nt, nd, n
  real(8), intent(in) :: tab(nt, nd), dtev(nt), ddens(nd)
  real(8), intent(in) :: at(n), ad(n), ne(n), na(n), pi
  real(8), intent(out) :: out(n)
  real(8) :: v(n)
  integer :: i
  call spline_table2d(nt, nd, dtev, ddens, tab, 4, n, at, ad, v)
  do i = 1, n
    out(i) = ((((ne(i) * na(i)) * 1.0d-6) * 10d0**v(i)) / 4d0) / pi
  end do
end subroutine summers_lines
