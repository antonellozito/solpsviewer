! The grid quantities of the metric set-up and the interpolations between
! cells, faces and vertices; the Python versions, with the same results,
! are in solpsviewer/mesh/metric.py. Pointer tables (n, 2) hold the
! 1-based start and count of each list; list values are kept in list
! order (index p) as the Python versions keep them.

subroutine cell_psi(ncv, nvx, nl, cvvxp, cvvx, vxfpsi, cvfpsi, dpsi)
  !f2py threadsafe
  implicit none
  integer, intent(in) :: ncv, nvx, nl
  integer, intent(in) :: cvvxp(ncv, 2), cvvx(nl)
  real(8), intent(in) :: vxfpsi(nvx)
  real(8), intent(out) :: cvfpsi(ncv), dpsi(ncv)
  integer :: ic, p
  real(8) :: hi, lo
  !$omp parallel do private(p, hi, lo)
  do ic = 1, ncv
    hi = vxfpsi(cvvx(cvvxp(ic, 1)))
    lo = hi
    do p = cvvxp(ic, 1) + 1, cvvxp(ic, 1) + cvvxp(ic, 2) - 1
      hi = max(hi, vxfpsi(cvvx(p)))
      lo = min(lo, vxfpsi(cvvx(p)))
    end do
    cvfpsi(ic) = 0.5d0 * (hi + lo)
    dpsi(ic) = abs(hi - lo)
  end do
end subroutine cell_psi


subroutine vertex_weights(style, nci, nw, nvx, ncv, nl, vxcvp, vxcv, cvvxp, &
                          cvvol, cvx, cvy, vxx, vxy, cvfpsi, vxfpsi, dpsi, w)
  !f2py threadsafe
  ! The weight of each of the nw (vertex, cell) pairs, numbered in the
  ! order of a loop over the vertices and their cells.
  implicit none
  integer, intent(in) :: style, nci, nw, nvx, ncv, nl
  integer, intent(in) :: vxcvp(nvx, 2), vxcv(nl), cvvxp(ncv, 2)
  real(8), intent(in) :: cvvol(ncv), cvx(ncv), cvy(ncv), vxx(nvx), vxy(nvx)
  real(8), intent(in) :: cvfpsi(ncv), vxfpsi(nvx), dpsi(ncv)
  real(8), intent(out) :: w(nw)
  integer :: iv, j, e, ic, ncvx, nup, ndown, neq, nodd
  logical :: inner, up, down
  real(8) :: nvc, vol, dist, diff, dmax, k, tri, wu, wd
  integer, allocatable :: first(:)

  allocate (first(nvx))
  first(1) = 1
  do iv = 2, nvx
    first(iv) = first(iv - 1) + vxcvp(iv - 1, 2)
  end do
  !$omp parallel do private(j, e, ic, ncvx, nup, ndown, neq, nodd, inner, &
  !$omp   up, down, nvc, vol, dist, diff, dmax, k, tri, wu, wd)
  do iv = 1, nvx
    ncvx = vxcvp(iv, 2)
    nup = 0
    ndown = 0
    neq = 0
    nodd = 0
    dmax = 0d0
    do j = 0, ncvx - 1
      ic = vxcv(vxcvp(iv, 1) + j)
      diff = cvfpsi(ic) - vxfpsi(iv)
      if (diff > 0d0) then
        nup = nup + 1
        dmax = max(dmax, dpsi(ic))
      else if (diff < 0d0) then
        ndown = ndown + 1
      else
        neq = neq + 1
      end if
      if (cvvxp(ic, 2) == 3 .or. cvvxp(ic, 2) > 4) nodd = nodd + 1
    end do
    do j = 0, ncvx - 1
      e = first(iv) + j
      ic = vxcv(vxcvp(iv, 1) + j)
      inner = ic <= nci
      nvc = dble(cvvxp(ic, 2))
      vol = cvvol(ic)
      dist = sqrt((cvx(ic) - vxx(iv))**2 + (cvy(ic) - vxy(iv))**2)
      diff = cvfpsi(ic) - vxfpsi(iv)
      up = diff > 0d0
      down = diff < 0d0
      select case (style)
      case (0)
        w(e) = (1d0 / nvc) * vol
      case (1)
        if (inner) then
          w(e) = 1d0 / nvc
        else
          w(e) = (1d0 / nvc) * vol
        end if
      case (2, 7, 8)
        if (.not. inner) then
          if (style == 2) then
            w(e) = 0.25d-3
          else
            w(e) = 0.25d-3 * dist
          end if
        else if (up) then
          w(e) = 2d0 * nup
        else if (down) then
          w(e) = 2d0 * ndown
        else
          w(e) = neq
        end if
      case (3)
        w(e) = 1d0
      case (4, 6)
        if (inner) then
          w(e) = 0.25d0
          if (ncvx == 3) then
            if (nvc == 5d0) then
              w(e) = 0.125d0
            else
              w(e) = 0.25d0
            end if
          end if
        else
          w(e) = 0.25d-3
        end if
        if (style == 6 .and. ncvx == 4) then
          if (inner) then
            w(e) = vol
          else
            w(e) = vol / 1d2
          end if
        end if
      case (5)
        w(e) = 1d0 / vol
      case (9)
        if (.not. inner) then
          w(e) = 0.25d-3 * dist
        else if (ncvx == 3) then
          if (nvc == 5d0) then
            w(e) = 0.125d0
          else
            w(e) = 0.25d0
          end if
        else
          k = dble(ncvx)
          tri = sqrt(2d0) * sqrt(dmax / dpsi(ic))
          if (nvc == 3d0) then
            wu = nup / (k * tri)
            wd = ndown / (k * tri)
          else
            wu = nup / k
            wd = ndown / k
          end if
          if (up) then
            w(e) = wu
          else if (down) then
            w(e) = wd
          else
            w(e) = 0d0
          end if
        end if
      case (10)
        if (inner) then
          w(e) = dist
        else
          w(e) = 0.25d-3 * dist
        end if
      case (11)
        if (nodd > 0) then
          w(e) = dist
        else if (inner) then
          w(e) = 0.25d0
        else
          w(e) = 0.25d-3
        end if
      end select
    end do
  end do
end subroutine vertex_weights


subroutine field_directions(nfc, nvx, ncv, nci, nl, fcvx, vxx, vxy, fcqalf, &
                            fcqbet, fcbb, fcht, cvfcp, cvfc, fceb, cvhy)
  !f2py threadsafe
  ! Unit vectors along B on the faces and the cell widths across the
  ! flux tubes (half the sum of fcHt |fcQalf(0)| over the faces, the full
  ! sum in guard cells).
  implicit none
  integer, intent(in) :: nfc, nvx, ncv, nci, nl
  integer, intent(in) :: fcvx(nfc, 2), cvfcp(ncv, 2), cvfc(nl)
  real(8), intent(in) :: vxx(nvx), vxy(nvx), fcqalf(nfc, 2), fcqbet(nfc, 2)
  real(8), intent(in) :: fcbb(nfc, 4), fcht(nfc)
  real(8), intent(out) :: fceb(nfc, 3), cvhy(ncv)
  integer :: f, ic, p
  real(8) :: dux, duy, du, sbf, r, e1, e2, e3, n, s
  !$omp parallel do private(dux, duy, du, sbf, r, e1, e2, e3, n)
  do f = 1, nfc
    dux = vxy(fcvx(f, 2)) - vxy(fcvx(f, 1))
    duy = -(vxx(fcvx(f, 2)) - vxx(fcvx(f, 1)))
    du = sqrt(dux**2 + duy**2)
    dux = dux / du
    duy = duy / du
    sbf = sign(1d0, fcqalf(f, 1) * fcqbet(f, 1) - fcqalf(f, 2) * fcqbet(f, 2))
    r = fcbb(f, 1) / fcbb(f, 4)
    e1 = r * (fcqalf(f, 1) * dux + sbf * fcqalf(f, 2) * duy)
    e2 = r * (-sbf * fcqalf(f, 2) * dux + fcqalf(f, 1) * duy)
    e3 = sbf * fcbb(f, 3) / fcbb(f, 4)
    n = sqrt(e1**2 + e2**2 + e3**2)
    fceb(f, 1) = e1 / n
    fceb(f, 2) = e2 / n
    fceb(f, 3) = e3 / n
  end do
  !$omp parallel do private(p, s)
  do ic = 1, ncv
    s = 0d0
    do p = cvfcp(ic, 1), cvfcp(ic, 1) + cvfcp(ic, 2) - 1
      s = s + fcht(cvfc(p)) * abs(fcqalf(cvfc(p), 1))
    end do
    if (ic <= nci) s = 0.5d0 * s
    cvhy(ic) = s
  end do
end subroutine field_directions


subroutine connection(ncv, nfc, nft, nlc, nlf, nlcf, ftcvp, ftcv, ftfcp, &
                      ftfc, fccv, fchc, fcht, cvfcp, cvfc, cvbb, cvvol, cvsz, &
                      closed, ftconn, fteps, ftbbav2, conn)
  !f2py threadsafe
  ! Parallel connection lengths: per flux tube the sum of the parallel
  ! cell lengths, the eps and <B^2> of closed tubes, and per cell the
  ! shorter way to an end of its open tube (the tube's total if closed).
  implicit none
  integer, intent(in) :: ncv, nfc, nft, nlc, nlf, nlcf
  integer, intent(in) :: ftcvp(nft, 2), ftcv(nlc), ftfcp(nft, 2), ftfc(nlf)
  integer, intent(in) :: fccv(nfc, 2), cvfcp(ncv, 2), cvfc(nlcf), closed(ncv)
  real(8), intent(in) :: fchc(nfc, 2), fcht(nfc), cvbb(ncv, 4), cvvol(ncv)
  real(8), intent(in) :: cvsz(ncv)
  real(8), intent(out) :: ftconn(nft), fteps(nft), ftbbav2(nft), conn(ncv)
  integer :: k, p, q, f, ic, a, n
  real(8) :: tt0, tt1, tt2, tt3, tc, l1, l2
  real(8), allocatable :: wrk0(:), wrk1(:)

  allocate (wrk0(ncv), wrk1(ncv))
  wrk1 = 0d0
  wrk0 = 0d0
  conn = 0d0
  ! summed face by face in tube order: kept serial
  do k = 1, nft
    if (ftfcp(k, 2) <= 0) cycle
    do p = ftfcp(k, 1), ftfcp(k, 1) + ftfcp(k, 2) - 1
      f = ftfc(p)
      wrk1(fccv(f, 1)) = wrk1(fccv(f, 1)) + fchc(f, 1)
      wrk1(fccv(f, 2)) = wrk1(fccv(f, 2)) + fchc(f, 2)
    end do
  end do
  do k = 1, nft
    if (ftfcp(k, 2) /= 0) cycle
    do p = ftcvp(k, 1), ftcvp(k, 1) + ftcvp(k, 2) - 1
      ic = ftcv(p)
      wrk1(ic) = fcht(cvfc(cvfcp(ic, 1)))
    end do
  end do
  do k = 1, nft
    do p = ftcvp(k, 1), ftcvp(k, 1) + ftcvp(k, 2) - 1
      ic = ftcv(p)
      wrk0(ic) = wrk1(ic) * cvbb(ic, 4) / cvbb(ic, 1)
    end do
  end do
  !$omp parallel do private(p, ic, tt0, tt1, tt2, tt3, tc, a, n, q, l1, l2)
  do k = 1, nft
    tt0 = 0d0
    tt1 = 0d0
    tt2 = 0d0
    tt3 = 0d0
    tc = 0d0
    a = ftcvp(k, 1)
    n = ftcvp(k, 2)
    do p = a, a + n - 1
      ic = ftcv(p)
      tt0 = tt0 + wrk1(ic)
      tt1 = tt1 + wrk1(ic) * cvvol(ic) / cvsz(ic)
      tt2 = tt2 + cvbb(ic, 4) * cvbb(ic, 4) * cvvol(ic)
      tt3 = tt3 + cvvol(ic)
      tc = tc + wrk0(ic)
    end do
    ftconn(k) = tc
    fteps(k) = 0d0
    ftbbav2(k) = 0d0
    if (closed(ftcv(a)) /= 0) then
      fteps(k) = tt0**2 / tt1
      ftbbav2(k) = tt2 / tt3
      do p = a, a + n - 1
        conn(ftcv(p)) = tc
      end do
      cycle
    end if
    do p = a, a + n - 1
      ic = ftcv(p)
      l1 = 0.5d0 * wrk0(ic)
      do q = p + 1, a + n - 1
        l1 = l1 + wrk0(ftcv(q))
      end do
      l2 = 0.5d0 * wrk0(ic)
      do q = a, p - 1
        l2 = l2 + wrk0(ftcv(q))
      end do
      conn(ic) = min(l1, l2)
    end do
  end do
end subroutine connection


subroutine poloidal_sign(ncv, nci, nft, nl, ftcvp, ftcv, closed, cvx, cvy, &
                         cvhx, cveb, signmf, r0, z0)
  !f2py threadsafe
  ! The sign of the poloidal field from the first closed tube (around its
  ! cvHx-weighted centre), else that of cvEb(1, 1). Sums in tube order with
  ! early exits: serial.
  implicit none
  integer, intent(in) :: ncv, nci, nft, nl
  integer, intent(in) :: ftcvp(nft, 2), ftcv(nl), closed(ncv)
  real(8), intent(in) :: cvx(ncv), cvy(ncv), cvhx(ncv), cveb(ncv, 3)
  real(8), intent(out) :: signmf, r0, z0
  integer :: k, p, ic
  real(8) :: t0, s

  r0 = 0d0
  z0 = 0d0
  t0 = 0d0
  if (any(closed(1:nci) /= 0)) then
    do k = 1, nft
      if (ftcvp(k, 2) <= 0) cycle
      if (closed(ftcv(ftcvp(k, 1))) == 0) cycle
      do p = ftcvp(k, 1), ftcvp(k, 1) + ftcvp(k, 2) - 1
        ic = ftcv(p)
        r0 = r0 + cvx(ic) * cvhx(ic)
        z0 = z0 + cvy(ic) * cvhx(ic)
        t0 = t0 + cvhx(ic)
      end do
      if (t0 /= 0d0) exit
    end do
  end if
  if (t0 > 0d0) then
    r0 = r0 / t0
    z0 = z0 / t0
    s = 0d0
    do k = 1, nft
      if (ftcvp(k, 2) <= 0) cycle
      if (closed(ftcv(ftcvp(k, 1))) == 0) cycle
      do p = ftcvp(k, 1), ftcvp(k, 1) + ftcvp(k, 2) - 1
        ic = ftcv(p)
        s = s - ((cvx(ic) - r0) * cveb(ic, 2)) + ((cvy(ic) - z0) * cveb(ic, 1))
      end do
      if (s /= 0d0) exit
    end do
    signmf = sign(1d0, s)
  else
    signmf = sign(1d0, cveb(1, 1))
  end if
end subroutine poloidal_sign


subroutine intface(nfc, ncv, nk, fccv, w, c, out)
  !f2py threadsafe
  ! Cell values to faces, weighted by the far cell's share of w.
  use, intrinsic :: ieee_arithmetic, only: ieee_fma
  implicit none
  integer, intent(in) :: nfc, ncv, nk
  integer, intent(in) :: fccv(nfc, 2)
  real(8), intent(in) :: w(nfc, 2), c(ncv, nk)
  real(8), intent(out) :: out(nfc, nk)
  integer :: f, k
  !$omp parallel do private(k)
  do f = 1, nfc
    do k = 1, nk
      out(f, k) = ieee_fma(w(f, 1), c(fccv(f, 2), k), w(f, 2) * c(fccv(f, 1), k)) &
                  / (w(f, 1) + w(f, 2))
    end do
  end do
end subroutine intface


subroutine intvertex(nvx, ncv, nl, nw, nk, vxcvp, vxcv, vxvol, c, out)
  !f2py threadsafe
  ! Cell values to vertices, weighted by 1/vxVol of each pair.
  implicit none
  integer, intent(in) :: nvx, ncv, nl, nw, nk
  integer, intent(in) :: vxcvp(nvx, 2), vxcv(nl)
  real(8), intent(in) :: vxvol(nw), c(ncv, nk)
  real(8), intent(out) :: out(nvx, nk)
  integer :: iv, k, p
  real(8) :: s, t
  !$omp parallel do private(k, p, s, t)
  do iv = 1, nvx
    s = 0d0
    do p = vxcvp(iv, 1), vxcvp(iv, 1) + vxcvp(iv, 2) - 1
      s = s + 1d0 / vxvol(p)
    end do
    do k = 1, nk
      t = 0d0
      do p = vxcvp(iv, 1), vxcvp(iv, 1) + vxcvp(iv, 2) - 1
        t = t + c(vxcv(p), k) / vxvol(p)
      end do
      out(iv, k) = t / (s + 1d-30)
    end do
  end do
end subroutine intvertex


subroutine intcell(ncv, nfc, nl, nw, cvfcp, cvfc, weights, face, out)
  !f2py threadsafe
  ! Face values to cells by the per-(cell, face) weights, each product
  ! added fused in list order, over the sum of the weights.
  use, intrinsic :: ieee_arithmetic, only: ieee_fma
  implicit none
  integer, intent(in) :: ncv, nfc, nl, nw
  integer, intent(in) :: cvfcp(ncv, 2), cvfc(nl)
  real(8), intent(in) :: weights(nw), face(nfc)
  real(8), intent(out) :: out(ncv)
  integer :: ic, p
  real(8) :: acc, ws
  !$omp parallel do private(p, acc, ws)
  do ic = 1, ncv
    acc = 0d0
    ws = 0d0
    do p = cvfcp(ic, 1), cvfcp(ic, 1) + cvfcp(ic, 2) - 1
      acc = ieee_fma(face(cvfc(p)), weights(p), acc)
      ws = ws + weights(p)
    end do
    out(ic) = acc / ws
  end do
end subroutine intcell


subroutine face_difference(nfc, ncv, nvx, nl, nw, direction, fccv, fcvx, fcqalf, &
                           fcqbet, fchc, fcht, vxcvp, vxcv, vxvol, c, out)
  !f2py threadsafe
  ! diff_p (direction 0) or diff_r (1): the cell difference by fcQalf
  ! plus the vertex difference by the face's cell widths over its length
  ! and fcQbet of the other direction, fused.
  use, intrinsic :: ieee_arithmetic, only: ieee_fma
  implicit none
  integer, intent(in) :: nfc, ncv, nvx, nl, nw, direction
  integer, intent(in) :: fccv(nfc, 2), fcvx(nfc, 2), vxcvp(nvx, 2), vxcv(nl)
  real(8), intent(in) :: fcqalf(nfc, 2), fcqbet(nfc, 2), fchc(nfc, 2)
  real(8), intent(in) :: fcht(nfc), vxvol(nw), c(ncv)
  real(8), intent(out) :: out(nfc)
  real(8), allocatable :: v(:)
  real(8) :: side
  integer :: f
  allocate (v(nvx))
  call intvertex(nvx, ncv, nl, nw, 1, vxcvp, vxcv, vxvol, c, v)
  !$omp parallel do private(side)
  do f = 1, nfc
    side = (v(fcvx(f, 2)) - v(fcvx(f, 1))) * (fchc(f, 1) + fchc(f, 2)) / fcht(f) &
           * fcqbet(f, 2 - direction)
    out(f) = ieee_fma(c(fccv(f, 2)) - c(fccv(f, 1)), fcqalf(f, 1 + direction), side)
  end do
end subroutine face_difference


subroutine div(ncv, nfc, nl, nk, fccv, cvfcp, cvfc, flux, out)
  !f2py threadsafe
  ! Divergence of face fluxes (nfc, 2, nk): both components out of cell
  ! 1 and into cell 2, added to each cell in face order (its faces
  ! sorted, so that the cells can be done in parallel).
  implicit none
  integer, intent(in) :: ncv, nfc, nl, nk
  integer, intent(in) :: fccv(nfc, 2), cvfcp(ncv, 2), cvfc(nl)
  real(8), intent(in) :: flux(nfc, 2, nk)
  real(8), intent(out) :: out(ncv, nk)
  integer :: ic, p, q, n, nmax, f, k, t
  integer, allocatable :: faces(:)
  real(8) :: s
  nmax = maxval(cvfcp(:, 2))
  !$omp parallel private(faces, p, q, n, f, k, t, s)
  allocate (faces(nmax))
  !$omp do
  do ic = 1, ncv
    n = 0
    do p = cvfcp(ic, 1), cvfcp(ic, 1) + cvfcp(ic, 2) - 1
      f = cvfc(p)
      if (any(faces(1:n) == f)) cycle
      q = n
      do while (q > 0)
        if (faces(q) < f) exit
        faces(q + 1) = faces(q)
        q = q - 1
      end do
      faces(q + 1) = f
      n = n + 1
    end do
    do k = 1, nk
      s = 0d0
      do t = 1, n
        f = faces(t)
        if (fccv(f, 1) == ic) then
          s = s + flux(f, 1, k)
          s = s + flux(f, 2, k)
        end if
        if (fccv(f, 2) == ic) then
          s = s - flux(f, 1, k)
          s = s - flux(f, 2, k)
        end if
      end do
      out(ic, k) = s
    end do
  end do
  !$omp end do
  deallocate (faces)
  !$omp end parallel
end subroutine div
