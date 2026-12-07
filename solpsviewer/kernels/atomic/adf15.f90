! Line emission from photon emissivity coefficient tables on the cells:
! a cubic spline in ln T at each table density, then in ln n, of the ln
! of the table, continued linearly beyond it; the Python version, with
! the same results, is solpsviewer/engine/adf15.py (emissivity).

subroutine adf15_emissivity(nb, kinds, ita, ida, teta, teda, pec, lot, &
                            wla, photon, n, ne, ni, ni1, nh, te, e, p)
  !f2py threadsafe
  ! kinds: 1 excitation (at max(T, lowest table T)), 2 recombination,
  ! 3 charge exchange, the blocks in this order; densities in cm-3, T in
  ! eV; e: the coefficients weighted with the densities, p: the same
  ! with the photon energy (photon / wavelength in A) of each line
  use, intrinsic :: ieee_arithmetic, only: ieee_fma
  implicit none
  integer, parameter :: mt = 35, md = 26
  integer, intent(in) :: nb, n, kinds(nb), ita(nb), ida(nb)
  real(8), intent(in) :: teta(mt, nb), teda(md, nb), pec(mt, md, nb)
  real(8), intent(in) :: lot(nb), wla(nb), photon
  real(8), intent(in) :: ne(n), ni(n), ni1(n), nh(n), te(n)
  real(8), intent(out) :: e(n), p(n)
  real(8), external :: spline_eval
  real(8) :: xt(mt, nb), ht(mt, nb), qt(mt, nb), d1t(mt, nb), d2t(mt, nb)
  real(8) :: d3t(mt, nb), yt(mt, md, nb), dyt(mt, md, nb)
  real(8) :: xd(md, nb), hd(md, nb), qd(md, nb), d1d(md, nb), d2d(md, nb)
  real(8) :: d3d(md, nb), xlot(nb)
  real(8) :: ypass(md), dyd(md), xk, xte, xne, peca, s(3), w(3), dens, stage
  integer :: i, j, k, nt, nd
  do j = 1, nb
    nt = ita(j)
    nd = ida(j)
    do k = 1, nt
      xt(k, j) = log(teta(k, j))
    end do
    call spline_setup(nt, xt(:, j), 0, ht(:, j), qt(:, j), d1t(:, j), &
                     d2t(:, j), d3t(:, j))
    do k = 1, nd
      yt(1:nt, k, j) = log(pec(1:nt, k, j))
      call spline_slopes(nt, qt(:, j), d1t(:, j), d2t(:, j), d3t(:, j), &
                        yt(:, k, j), dyt(:, k, j))
    end do
    do k = 1, nd
      xd(k, j) = log(teda(k, j))
    end do
    call spline_setup(nd, xd(:, j), 0, hd(:, j), qd(:, j), d1d(:, j), &
                     d2d(:, j), d3d(:, j))
    xlot(j) = log(lot(j))
  end do
  !$omp parallel do private(ypass, dyd, xk, xte, xne, peca, s, w, dens, &
  !$omp stage, j, k, nt, nd) if (n > 1000)
  do i = 1, n
    s = 0d0
    w = 0d0
    xte = log(te(i))
    xne = log(ne(i))
    do j = 1, nb
      nt = ita(j)
      nd = ida(j)
      xk = xte
      if (kinds(j) == 1 .and. te(i) < lot(j)) xk = xlot(j)
      do k = 1, nd
        ypass(k) = spline_eval(nt, xt(:, j), ht(:, j), yt(:, k, j), &
                              dyt(:, k, j), xk)
      end do
      call spline_slopes(nd, qd(:, j), d1d(:, j), d2d(:, j), d3d(:, j), &
                        ypass, dyd)
      peca = exp(spline_eval(nd, xd(:, j), hd(:, j), ypass, dyd, xne))
      if (kinds(j) == 3) then
        dens = nh(i)
      else
        dens = ne(i)
      end if
      if (kinds(j) == 1) then
        stage = ni(i)
      else
        stage = ni1(i)
      end if
      s(kinds(j)) = s(kinds(j)) + peca
      w(kinds(j)) = w(kinds(j)) + (((peca * dens) * stage) * photon) / wla(j)
    end do
    e(i) = ieee_fma(s(3) * nh(i), ni1(i), &
                    ieee_fma(s(1) * ne(i), ni(i), (s(2) * ne(i)) * ni1(i)))
    p(i) = (w(1) + w(2)) + w(3)
  end do
end subroutine adf15_emissivity
