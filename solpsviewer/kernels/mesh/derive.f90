! The loops over grid elements of the grid derivation; the Python
! versions, with the same results, are in solpsviewer/mesh/derive.py.

subroutine flux_surfaces(nfs, nfc, nvx, nl, fsfcp, fsfc, fcvx, fcfs, vxfs)
  !f2py threadsafe
  ! The flux surface of each face (the last surface listing it) and of
  ! each vertex (the first). Order matters: serial.
  implicit none
  integer, intent(in) :: nfs, nfc, nvx, nl
  integer, intent(in) :: fsfcp(nfs, 2), fsfc(nl), fcvx(nfc, 2)
  integer, intent(out) :: fcfs(nfc), vxfs(nvx)
  integer :: ifs, p, f, j
  fcfs = 0
  vxfs = 0
  do ifs = 1, nfs
    do p = fsfcp(ifs, 1), fsfcp(ifs, 1) + fsfcp(ifs, 2) - 1
      f = fsfc(p)
      fcfs(f) = ifs
      do j = 1, 2
        if (vxfs(fcvx(f, j)) == 0) vxfs(fcvx(f, j)) = ifs
      end do
    end do
  end do
end subroutine flux_surfaces


subroutine xpoint_candidates(nvx, nfc, ncv, nlf, nlc, vxfcp, vxfc, vxcvp, &
                             vxcv, fcfs, cvreg, isx, core)
  !f2py threadsafe
  ! Vertices with at least four faces, exactly four of them on flux
  ! surfaces (isx), and whether one of their cells is in region 1.
  implicit none
  integer, intent(in) :: nvx, nfc, ncv, nlf, nlc
  integer, intent(in) :: vxfcp(nvx, 2), vxfc(nlf), vxcvp(nvx, 2), vxcv(nlc)
  integer, intent(in) :: fcfs(nfc), cvreg(ncv)
  integer, intent(out) :: isx(nvx), core(nvx)
  integer :: iv, p, n
  !$omp parallel do private(p, n)
  do iv = 1, nvx
    isx(iv) = 0
    core(iv) = 0
    if (vxfcp(iv, 2) < 4) cycle
    n = 0
    do p = vxfcp(iv, 1), vxfcp(iv, 1) + vxfcp(iv, 2) - 1
      if (fcfs(vxfc(p)) /= 0) n = n + 1
    end do
    if (n /= 4) cycle
    isx(iv) = 1
    do p = vxcvp(iv, 1), vxcvp(iv, 1) + vxcvp(iv, 2) - 1
      if (cvreg(vxcv(p)) == 1) core(iv) = 1
    end do
  end do
end subroutine xpoint_candidates


subroutine surface_ends(nfs, nfc, nvx, nl, nlf, ifs, fsfcp, fsfc, fcvx, &
                        vxfcp, vxfc, fcfs, ends, nends)
  !f2py threadsafe
  ! The vertices of the faces of surface ifs that touch only one face of
  ! that surface, in face order (at most two per face).
  implicit none
  integer, intent(in) :: nfs, nfc, nvx, nl, nlf, ifs
  integer, intent(in) :: fsfcp(nfs, 2), fsfc(nl), fcvx(nfc, 2)
  integer, intent(in) :: vxfcp(nvx, 2), vxfc(nlf), fcfs(nfc)
  integer, intent(out) :: ends(2 * nl), nends
  integer :: p, j, q, iv, n
  nends = 0
  ends = 0
  do p = fsfcp(ifs, 1), fsfcp(ifs, 1) + fsfcp(ifs, 2) - 1
    do j = 1, 2
      iv = fcvx(fsfc(p), j)
      n = 0
      do q = vxfcp(iv, 1), vxfcp(iv, 1) + vxfcp(iv, 2) - 1
        if (fcfs(vxfc(q)) == ifs) n = n + 1
      end do
      if (n == 1) then
        nends = nends + 1
        ends(nends) = iv
      end if
    end do
  end do
end subroutine surface_ends


subroutine face_chain(n, nfc, faces, fcvx, chain, ok)
  !f2py threadsafe
  ! The faces ordered so that neighbours share a vertex: from the first
  ! face, each round adds the first unused face at the left end, then the
  ! one at the right end; ok = 0 when a round adds none. Serial by nature.
  implicit none
  integer, intent(in) :: n, nfc
  integer, intent(in) :: faces(n), fcvx(nfc, 2)
  integer, intent(out) :: chain(n), ok
  integer, allocatable :: unused(:), buf(:)
  integer :: nu, head, tail, vl, vr, side, k, j, f, vx, other
  logical :: grown
  ok = 1
  chain = 0
  if (n == 0) return
  allocate (unused(n), buf(2 * n))
  unused(1:n - 1) = faces(2:n)
  nu = n - 1
  head = n
  tail = n
  buf(n) = faces(1)
  vl = fcvx(faces(1), 1)
  vr = fcvx(faces(1), 2)
  do while (nu > 0)
    grown = .false.
    do side = 1, 2
      if (side == 1) then
        vx = vl
      else
        vx = vr
      end if
      do k = 1, nu
        f = unused(k)
        if (fcvx(f, 1) /= vx .and. fcvx(f, 2) /= vx) cycle
        if (vx == fcvx(f, 1)) then
          other = fcvx(f, 2)
        else
          other = fcvx(f, 1)
        end if
        if (side == 1) then
          head = head - 1
          buf(head) = f
          vl = other
        else
          tail = tail + 1
          buf(tail) = f
          vr = other
        end if
        do j = k, nu - 1
          unused(j) = unused(j + 1)
        end do
        nu = nu - 1
        grown = .true.
        exit
      end do
    end do
    if (.not. grown) then
      ok = 0
      return
    end if
  end do
  chain = buf(head:tail)
end subroutine face_chain
