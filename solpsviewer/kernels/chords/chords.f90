! The cell or EIRENE triangle holding each point of a chord: the R-Z box
! of the mesh cut into 200 x 200 squares, the polygons that reach each
! square linked in their order, the last polygon tried first; the Python
! version, with the same results, is solpsviewer/engine/chords.py. The
! searches are not parallel: each starts from the polygon of the last.

subroutine chord_cover(np1, ptr, ne, sides, bounds, head, nxt, poly, npos)
  !f2py threadsafe
  ! ptr: the first side of each polygon (from 1) and one after the last;
  ! sides(:, k): r1 z1 r2 z2; head: the first link of each square, nxt
  ! the next link, poly the polygon of a link; npos: links used (-1 when
  ! there are too many)
  implicit none
  integer, parameter :: nc = 200, nl = 500000
  integer, intent(in) :: np1, ne, ptr(np1)
  real(8), intent(in) :: sides(4, ne), bounds(4)
  integer, intent(out) :: head(200, 200), nxt(500000), poly(500000), npos
  integer, external :: chord_ipos
  real(8), external :: chord_pos
  integer :: xmin(nc), xmax(nc), ymin, ymax, ip, k, ir, iz, j
  real(8) :: r1, z1, r2, z2, r, z
  head = 0
  nxt = 0
  poly = 0
  npos = 0
  do ip = 1, np1 - 1
    xmin = nc + 1
    xmax = 0
    ymin = nc + 1
    ymax = 0
    do k = ptr(ip), ptr(ip + 1) - 1
      r1 = sides(1, k)
      z1 = sides(2, k)
      r2 = sides(3, k)
      z2 = sides(4, k)
      ir = chord_ipos(r1, bounds(1), bounds(2))
      iz = chord_ipos(z1, bounds(3), bounds(4))
      ymin = min(ymin, iz)
      ymax = max(ymax, iz)
      xmin(iz) = min(xmin(iz), ir)
      xmax(iz) = max(xmax(iz), ir)
      do ir = chord_ipos(min(r1, r2), bounds(1), bounds(2)) + 1, &
              chord_ipos(max(r1, r2), bounds(1), bounds(2))
        r = chord_pos(ir, bounds(1), bounds(2))
        z = ieee_fma_d((z2 - z1) / (r2 - r1), r - r1, z1)
        iz = chord_ipos(z, bounds(3), bounds(4))
        ymin = min(ymin, iz)
        ymax = max(ymax, iz)
        xmin(iz) = min(xmin(iz), ir - 1)
        xmax(iz) = max(xmax(iz), ir)
      end do
      do iz = chord_ipos(min(z1, z2), bounds(3), bounds(4)) + 1, &
              chord_ipos(max(z1, z2), bounds(3), bounds(4))
        z = chord_pos(iz, bounds(3), bounds(4))
        r = ieee_fma_d((r2 - r1) / (z2 - z1), z - z1, r1)
        ir = chord_ipos(r, bounds(1), bounds(2))
        ymin = min(ymin, iz - 1)
        ymax = max(ymax, iz)
        xmin(iz - 1) = min(xmin(iz - 1), ir)
        xmax(iz - 1) = max(xmax(iz - 1), ir)
        xmin(iz) = min(xmin(iz), ir)
        xmax(iz) = max(xmax(iz), ir)
      end do
    end do
    do iz = ymin, ymax
      do ir = xmin(iz), xmax(iz)
        npos = npos + 1
        if (npos > nl) then
          npos = -1
          return
        end if
        poly(npos) = ip
        if (head(ir, iz) == 0) then
          head(ir, iz) = npos
        else
          j = head(ir, iz)
          do while (nxt(j) /= 0)
            j = nxt(j)
          end do
          nxt(j) = npos
        end if
      end do
    end do
  end do
contains
  real(8) function ieee_fma_d(a, b, c)
    use, intrinsic :: ieee_arithmetic, only: ieee_fma
    real(8), intent(in) :: a, b, c
    ieee_fma_d = ieee_fma(a, b, c)
  end function ieee_fma_d
end subroutine chord_cover


integer function chord_ipos(x, xlo, xhi)
  !f2py threadsafe
  ! the square (from 1) of x between xlo and xhi
  use, intrinsic :: ieee_arithmetic, only: ieee_fma
  implicit none
  real(8), intent(in) :: x, xlo, xhi
  chord_ipos = int(ieee_fma((x - xlo) / (xhi - xlo) * 200d0, 0.999999d0, 1d0))
end function chord_ipos


real(8) function chord_pos(i, xlo, xhi)
  !f2py threadsafe
  ! the lower edge of square i
  implicit none
  integer, intent(in) :: i
  real(8), intent(in) :: xlo, xhi
  chord_pos = xlo + (real(i - 1, 8) * (xhi - xlo)) / (200d0 * 0.999999d0)
end function chord_pos


integer function chord_square_list(x, y, z, bounds, head, r, zz)
  !f2py threadsafe
  ! the first link of the square of the point, 0 outside the box
  use, intrinsic :: ieee_arithmetic, only: ieee_fma
  implicit none
  real(8), intent(in) :: x, y, z, bounds(4)
  integer, intent(in) :: head(200, 200)
  real(8), intent(out) :: r, zz
  integer, external :: chord_ipos
  r = sqrt(ieee_fma(x, x, y * y))
  zz = z
  chord_square_list = 0
  if (r < bounds(1) .or. r > bounds(2) .or. zz < bounds(3) .or. &
      zz > bounds(4)) return
  chord_square_list = head(chord_ipos(r, bounds(1), bounds(2)), &
                           chord_ipos(zz, bounds(3), bounds(4)))
end function chord_square_list


subroutine chord_find_cells(npt, px, py, pz, bounds, head, nl, nxt, poly, &
                            nci, ncv, cvfcp, nfp, cvfc, nfc, fcvx, nvx, vxx, &
                            vxy, last0, found, last)
  !f2py threadsafe
  ! found: the cell (from 1, 0 for none) of each point
  implicit none
  integer, intent(in) :: npt, nl, nci, ncv, nfp, nfc, nvx
  real(8), intent(in) :: px(npt), py(npt), pz(npt), bounds(4)
  integer, intent(in) :: head(200, 200), nxt(nl), poly(nl)
  integer, intent(in) :: cvfcp(ncv, 2), cvfc(nfp), fcvx(nfc, 2)
  real(8), intent(in) :: vxx(nvx), vxy(nvx)
  integer, intent(in) :: last0
  integer, intent(out) :: found(npt), last
  integer, external :: chord_square_list
  logical, external :: chord_inside_cell
  real(8) :: r, z
  integer :: i, j
  last = last0
  do i = 1, npt
    found(i) = 0
    j = chord_square_list(px(i), py(i), pz(i), bounds, head, r, z)
    if (j == 0) cycle
    if (chord_inside_cell(last, r, z, nci, ncv, cvfcp, nfp, cvfc, nfc, &
                          fcvx, nvx, vxx, vxy)) then
      found(i) = last
      cycle
    end if
    do while (j /= 0)
      last = poly(j)
      j = nxt(j)
      if (chord_inside_cell(last, r, z, nci, ncv, cvfcp, nfp, cvfc, nfc, &
                            fcvx, nvx, vxx, vxy)) then
        found(i) = last
        exit
      end if
    end do
  end do
end subroutine chord_find_cells


logical function chord_inside_cell(ic, r, z, nci, ncv, cvfcp, nfp, cvfc, &
                                   nfc, fcvx, nvx, vxx, vxy)
  !f2py threadsafe
  ! the winding angle of the faces of cell ic around (r, z), the faces
  ! joined at their vertices in the order they come
  implicit none
  integer, intent(in) :: ic, nci, ncv, nfp, nfc, nvx
  integer, intent(in) :: cvfcp(ncv, 2), cvfc(nfp), fcvx(nfc, 2)
  real(8), intent(in) :: r, z, vxx(nvx), vxy(nvx)
  real(8), external :: chord_term
  real(8), parameter :: two_pi = 2d0 * 3.141592653589793238462643383280d0
  logical :: done(cvfcp(max(1, min(ic, ncv)), 2)), progress
  integer :: i, n, f, a, b, v1, v2, p, q
  real(8) :: angle
  chord_inside_cell = .false.
  if (ic <= 0 .or. ic > nci) return
  n = cvfcp(ic, 2)
  done = .false.
  f = cvfc(cvfcp(ic, 1))
  v1 = fcvx(f, 1)
  v2 = fcvx(f, 2)
  angle = chord_term(vxx(v1), vxy(v1), vxx(v2), vxy(v2), r, z)
  done(1) = .true.
  do while (v1 /= v2)
    progress = .false.
    do i = 2, n
      if (done(i)) cycle
      f = cvfc(cvfcp(ic, 1) + i - 1)
      a = fcvx(f, 1)
      b = fcvx(f, 2)
      if (a == v1) then
        p = b
        q = a
        v1 = b
      else if (a == v2) then
        p = a
        q = b
        v2 = b
      else if (b == v1) then
        p = a
        q = b
        v1 = a
      else if (b == v2) then
        p = b
        q = a
        v2 = a
      else
        cycle
      end if
      done(i) = .true.
      progress = .true.
      angle = angle + chord_term(vxx(p), vxy(p), vxx(q), vxy(q), r, z)
    end do
    if (.not. progress) exit
  end do
  chord_inside_cell = nint(angle / two_pi) /= 0
end function chord_inside_cell


real(8) function chord_term(r1, z1, r2, z2, r, z)
  !f2py threadsafe
  ! the angle the side from (r1, z1) to (r2, z2) is seen under from (r, z)
  use, intrinsic :: ieee_arithmetic, only: ieee_fma
  implicit none
  real(8), intent(in) :: r1, z1, r2, z2, r, z
  chord_term = atan2(ieee_fma(r1 - r, z2 - z, -((z1 - z) * (r2 - r))), &
                     ieee_fma(r1 - r, r2 - r, (z1 - z) * (z2 - z)))
end function chord_term


subroutine chord_find_triangles(npt, px, py, pz, bounds, head, nl, nxt, &
                                poly, ntri, necke, nk, xt, yt, last0, found, &
                                last)
  !f2py threadsafe
  ! found: the triangle (from 1, 0 for none) of each point
  implicit none
  integer, intent(in) :: npt, nl, ntri, nk
  real(8), intent(in) :: px(npt), py(npt), pz(npt), bounds(4)
  integer, intent(in) :: head(200, 200), nxt(nl), poly(nl), necke(3, ntri)
  real(8), intent(in) :: xt(nk), yt(nk)
  integer, intent(in) :: last0
  integer, intent(out) :: found(npt), last
  integer, external :: chord_square_list
  logical, external :: chord_inside_triangle
  real(8) :: r, z
  integer :: i, j
  last = last0
  do i = 1, npt
    found(i) = 0
    j = chord_square_list(px(i), py(i), pz(i), bounds, head, r, z)
    if (j == 0) cycle
    if (chord_inside_triangle(last, r, z, ntri, necke, nk, xt, yt)) then
      found(i) = last
      cycle
    end if
    do while (j /= 0)
      last = poly(j)
      j = nxt(j)
      if (chord_inside_triangle(last, r, z, ntri, necke, nk, xt, yt)) then
        found(i) = last
        exit
      end if
    end do
  end do
end subroutine chord_find_triangles


logical function chord_inside_triangle(t, r, z, ntri, necke, nk, xt, yt)
  !f2py threadsafe
  ! (r, z) on the same side of the three sides of triangle t
  use, intrinsic :: ieee_arithmetic, only: ieee_fma
  implicit none
  integer, intent(in) :: t, ntri, nk, necke(3, ntri)
  real(8), intent(in) :: r, z, xt(nk), yt(nk)
  real(8) :: x1, y1, x2, y2, x3, y3, s1, s2, s3
  x1 = xt(necke(1, t))
  y1 = yt(necke(1, t))
  x2 = xt(necke(2, t))
  y2 = yt(necke(2, t))
  x3 = xt(necke(3, t))
  y3 = yt(necke(3, t))
  s1 = ieee_fma(x2 - x1, z - y1, -((y2 - y1) * (r - x1)))
  s2 = ieee_fma(x3 - x2, z - y2, -((y3 - y2) * (r - x2)))
  s3 = ieee_fma(x1 - x3, z - y3, -((y1 - y3) * (r - x3)))
  chord_inside_triangle = (s1 <= 0d0 .and. s2 <= 0d0 .and. s3 <= 0d0) .or. &
                          (s1 >= 0d0 .and. s2 >= 0d0 .and. s3 >= 0d0)
end function chord_inside_triangle
