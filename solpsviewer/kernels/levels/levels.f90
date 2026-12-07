! Contour levels by proportion (clvp, eclvp); the Python versions, with
! the same results, are in solpsviewer/engine/stack.py.

subroutine selection_order(n, a, ind)
  !f2py threadsafe
  ! The order of b2plot's sortda: for each place in turn the first
  ! smallest of the remaining values is swapped into it when it is
  ! smaller than the value there (nothing is smaller than NaN, NaN is
  ! never the smallest). The first smallest remaining value comes from a
  ! tree over the places (the smaller value, then the smaller place):
  ! n log n instead of n^2, the same order. Each step needs the one
  ! before: serial.
  use, intrinsic :: ieee_arithmetic, only: ieee_value, ieee_positive_inf
  implicit none
  integer, intent(in) :: n
  real(8), intent(in) :: a(n)
  integer, intent(out) :: ind(n)
  integer, allocatable :: t(:)
  real(8), allocatable :: key(:)
  integer :: nl, p, m, i
  real(8) :: inf
  do i = 1, n
    ind(i) = i
  end do
  if (n < 2) return
  inf = ieee_value(inf, ieee_positive_inf)
  allocate (key(n))
  do i = 1, n
    key(i) = a(i)
    if (a(i) /= a(i)) key(i) = inf
  end do
  nl = 1
  do while (nl < n)
    nl = 2 * nl
  end do
  allocate (t(2 * nl - 1))
  t = 0
  do i = 1, n
    t(nl - 1 + i) = i
  end do
  do i = nl - 1, 1, -1
    t(i) = pick(t(2 * i), t(2 * i + 1))
  end do
  do p = 1, n - 1
    m = t(1)
    if (m /= p .and. a(ind(p)) == a(ind(p))) then
      i = ind(p)
      ind(p) = ind(m)
      ind(m) = i
      call update(m)
    end if
    t(nl - 1 + p) = 0
    call update(p)
  end do
contains
  integer function pick(i, j)
    integer, intent(in) :: i, j
    pick = i
    if (i == 0) then
      pick = j
    else if (j /= 0) then
      if (key(ind(j)) < key(ind(i)) .or. &
          (key(ind(j)) == key(ind(i)) .and. j < i)) pick = j
    end if
  end function pick
  subroutine update(i)
    integer, intent(in) :: i
    integer :: k
    k = (nl - 1 + i) / 2
    do while (k >= 1)
      t(k) = pick(t(2 * k), t(2 * k + 1))
      k = k / 2
    end do
  end subroutine update
end subroutine selection_order


subroutine proportional_levels(n, values, vol, npplvp, npplvm, levels, &
                               nlev, status)
  !f2py threadsafe
  ! Levels that split the integral of |value| vol in equal parts (npplvm
  ! of the negative part first when npplvm > 0), as b2plot's clvp, which
  ! keeps the levels in the front of its sorted data array; the first
  ! interpolated level starts from 0 (b2plot reads before the array).
  ! status 1: no nonzero data.
  use, intrinsic :: ieee_arithmetic, only: ieee_fma
  implicit none
  integer, intent(in) :: n, npplvp, npplvm
  real(8), intent(in) :: values(n), vol(n)
  real(8), intent(out) :: levels(n)
  integer, intent(out) :: nlev, status
  real(8), allocatable :: w(:)
  integer, allocatable :: ind(:)
  real(8) :: tot, neg, vtot, tt, v, d, f, wh, dh
  integer :: i, mi, k, kk, ll, lv, mm, nn, npoplv, first, j

  allocate (w(n), ind(n))
  w = values
  levels = 0d0
  nlev = 0
  status = 0
  call selection_order(n, w, ind)
  tot = 0d0
  neg = 0d0
  vtot = 0d0
  do i = 1, n
    tot = tot + abs(values(i) * vol(i))
    if (values(i) < 0d0) neg = ieee_fma(-values(i), vol(i), neg)
    vtot = vtot + vol(i)
  end do
  if (tot <= 0d0) then
    status = 1
    return
  end if
  npoplv = abs(npplvp)
  tt = 0d0
  v = 0d0
  lv = 0
  mm = 1
  nn = npoplv - 1
  if (npplvm > 0 .and. neg > 0d0) then
    nn = nn + npplvm - 1
    d = neg / npplvm
    f = d
    do mi = mm, n
      if (lv < npplvm - 1) then
        k = ind(mi)
        tt = tt + abs(w(k) * vol(k))
        v = v + vol(k)
        if (tt >= f) then
          lv = lv + 1
          if (lv == npplvm - 1) mm = mi + 1
          w(lv) = w(k)
          f = f + d
        end if
      end if
    end do
  end if
  if (npplvm >= 0) then
    first = 0
    do mi = mm, n
      if (first == 0) then
        if (w(ind(mi)) > 0d0) first = mi
      end if
    end do
    mm = first
    if (npplvp >= 0) then
      nn = nn + 1
      lv = lv + 1
      w(lv) = 0d0
    end if
    tot = tot - neg
  end if
  if (npoplv > 0 .and. tot > 0d0) then
    d = tot / npoplv
    f = d
    k = 0
    do mi = max(mm, 1), n
      if (lv < nn) then
        kk = k
        k = ind(mi)
        tt = tt + abs(w(k) * vol(k))
        v = v + vol(k)
        if (tt >= f) then
          ll = int(tt / d)
          if (ll - 1 > lv + 1) then
            wh = 0d0
            if (kk > 0) wh = w(kk)
            dh = (w(k) - wh) / (ll - lv)
            do j = lv + 1, ll - 1
              lv = lv + 1
              wh = wh + dh
              w(lv) = wh
            end do
          end if
          if (lv < nn) then
            lv = lv + 1
            w(lv) = w(k)
            f = f + d
          end if
        end if
      end if
    end do
  end if
  nlev = lv
  levels(1:lv) = w(1:lv)
end subroutine proportional_levels
