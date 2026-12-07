! The bremsstrahlung per ion EIRENE computes; the Python version, with
! the same results, is in solpsviewer/engine/brems.py.

subroutine brems(n, te, ne, z, out)
  !f2py threadsafe
  ! W per ion of charge z at te (eV) and ne (cm-3)
  use, intrinsic :: ieee_arithmetic, only: ieee_fma
  implicit none
  integer, intent(in) :: n
  real(8), intent(in) :: te(n), ne(n), z
  real(8), intent(out) :: out(n)
  real(8), parameter :: glog(17) = (/ -3.0d0, -2.75d0, -2.5d0, -2.25d0, &
    -2.0d0, -1.75d0, -1.5d0, -1.25d0, -1.0d0, -0.75d0, -0.5d0, -0.25d0, &
    0.0d0, 0.25d0, 0.5d0, 0.75d0, 1.0d0 /)
  real(8), parameter :: ga(17) = (/ 1.139d0, 1.151d0, 1.167d0, 1.189d0, &
    1.215d0, 1.248d0, 1.283d0, 1.326d0, 1.370d0, 1.411d0, 1.431d0, &
    1.436d0, 1.433d0, 1.415d0, 1.379d0, 1.338d0, 1.296d0 /)
  integer :: i, k
  real(8) :: z2, g, gaunt, t1, t2, t3
  if (z == 0d0) then
    out = 0d0
    return
  end if
  z2 = z * z
  !$omp parallel do private(g, gaunt, t1, t2, t3, k) if (n > 20000)
  do i = 1, n
    g = log10(z2 * 13.6d0 / te(i))
    if (g <= -3d0) then
      gaunt = 1d0 - 0.417d0 / g
    else if (g >= 1d0) then
      gaunt = 1d0 + 0.296d0 / g
    else
      k = 1
      do while (g > glog(k))
        k = k + 1
      end do
      k = min(k - 1, 15)
      t1 = (g - glog(k + 1)) * (g - glog(k + 2)) / &
           ((glog(k) - glog(k + 1)) * (glog(k) - glog(k + 2)))
      t2 = (g - glog(k)) * (g - glog(k + 2)) / &
           ((glog(k + 1) - glog(k)) * (glog(k + 1) - glog(k + 2)))
      t3 = (g - glog(k)) * (g - glog(k + 1)) / &
           ((glog(k + 2) - glog(k)) * (glog(k + 2) - glog(k + 1)))
      gaunt = ieee_fma(t3, ga(k + 2), ieee_fma(t1, ga(k), t2 * ga(k + 1)))
    end if
    out(i) = 1.54d-32 * te(i)**0.5d0 * z2 * gaunt * ne(i)
  end do
end subroutine brems
